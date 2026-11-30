package org.exactlearner.engine;

import org.exactlearner.parser.OWLParser;
import org.experiments.workload.WorkloadManager;
import org.semanticweb.owlapi.model.OWLOntology;
import org.semanticweb.owlapi.model.OWLOntologyManager;

import java.util.ArrayList;
import java.util.List;

public class NLPLLMEngine extends LLMEngine {

    public enum Wording {
        // queryFormat nlp: "Can X be considered a subcategory of 'Y'?"
        QUESTION,
        // queryFormat nlp-statement: "Every X is a Y.", whose question form's "can ... be
        // considered" invites a True.
        STATEMENT,
        // queryFormat nlp-statement2: STATEMENT, byte-identical on class pairs, but complex
        // sides reworded. Under STATEMENT Mistral-7b accepted "Every Thing is something that r
        // some (A that is also B that is also ...)", giving 8-23 owl:Thing axioms per C2 run
        // (micro P .24 vs .96 for QUESTION, jobs 4507601-10).
        STATEMENT2
    }

    private final Wording wording;

    public NLPLLMEngine(OWLOntology ontology, OWLOntologyManager manager, WorkloadManager workloadManager) {
        super(ontology, manager, workloadManager);
        this.wording = Wording.QUESTION;
    }

    public NLPLLMEngine(OWLOntology ontology, OWLOntologyManager manager, WorkloadManager workloadManager, OWLParser parser, AxiomSimplifier simplifier) {
        this(ontology, manager, workloadManager, parser, simplifier, Wording.QUESTION);
    }

    public NLPLLMEngine(OWLOntology ontology, OWLOntologyManager manager, WorkloadManager workloadManager, OWLParser parser, AxiomSimplifier simplifier, Wording wording) {
        super(ontology, manager, workloadManager, parser, simplifier);
        this.wording = wording;
    }

    public static Wording wordingFor(String queryFormat) {
        return switch (queryFormat) {
            case "nlp-statement" -> Wording.STATEMENT;
            case "nlp-statement2" -> Wording.STATEMENT2;
            default -> Wording.QUESTION;
        };
    }

    // Overrides buildMessage rather than runTaskAndGetResult so that queryFor()
    // produces exactly the string that would be sent. The order below is the
    // same as the previous runTaskAndGetResult override: collapse doubled
    // spaces, rephrase, then let the superclass collapse again.
    @Override
    protected String buildMessage(String rendered) {
        String message = rendered.replace("  ", " ");
        if (wording == Wording.STATEMENT2 && message.contains(" SubClassOf ")) {
            return super.buildMessage(statement2(message));
        }
        return super.buildMessage(addExtraSemantic(message));
    }

    private String addExtraSemantic(String message) {
        if (message.contains(" SubClassOf ")) {
            var parts = message.split(" SubClassOf ", 2);
            String pt1 = addExtraSemantic(parts[0]);
            String pt2 = addExtraSemantic(parts[1]);
            if (wording != Wording.QUESTION) {
                return asStatement(pt1, pt2);
            }
            return "Can " + pt1 + " be considered a subcategory of '" + pt2 + "'?";
        } else if (message.contains(" and ")) {
            var parts = message.split(" and ", 2);
            return addExtraSemantic(parts[0]) + " that is also " + addExtraSemantic(parts[1]);
        } else if (message.contains(" some ")) {
            var parts = message.split(" some ", 2);
            return "something that " + addExtraSemantic(parts[0]) + " some " + addExtraSemantic(parts[1]);
        } else if (message.startsWith("(") && message.endsWith(")")) {
            return addExtraSemantic(message.substring(1, message.length() - 1));
        } else {
            return message;
        }
    }

    static String asStatement(String sub, String sup) {
        String subject = sub.startsWith("something ") ? "Everything " + sub.substring("something ".length())
                : "Every " + sub;
        String object = sup.startsWith("something ") ? sup : article(sup) + " " + sup;
        return subject + " is " + object + ".";
    }

    private static String article(String noun) {
        return !noun.isEmpty() && "aeiouAEIOU".indexOf(noun.charAt(0)) >= 0 ? "an" : "a";
    }

    // --- nlp-statement2 -------------------------------------------------------

    private sealed interface Node permits Atom, And, Some {}
    private record Atom(String name) implements Node {}
    private record And(List<Node> parts) implements Node {}
    private record Some(String role, Node filler) implements Node {}

    /** A rendered Manchester "C SubClassOf D" as an nlp-statement2 sentence. */
    static String statement2(String message) {
        String[] sides = message.split(" SubClassOf ", 2);
        Node sub = parse(sides[0]);
        Node sup = parse(sides[1]);
        String subject = isTop(sub) ? "Everything without exception"
                : sub instanceof Atom a ? "Every " + a.name()
                : "Everything that " + clauses(sub);
        String object = sup instanceof Atom a ? article(a.name()) + " " + a.name()
                : "something that " + clauses(sup);
        return subject + " is " + object + ".";
    }

    private static boolean isTop(Node n) {
        return n instanceof Atom a && (a.name().equals("Thing") || a.name().equals("owl:Thing"));
    }

    // "is at the same time a A and a B, and that has part some C": the atoms in one
    // clause, so an incoherent conjunction reads as one, then one clause per existential.
    private static String clauses(Node n) {
        List<Node> parts = n instanceof And and ? and.parts() : List.of(n);
        List<String> atoms = new ArrayList<>();
        List<String> out = new ArrayList<>();
        for (Node p : parts) {
            if (p instanceof Atom a && !isTop(p)) atoms.add(article(a.name()) + " " + a.name());
            else if (p instanceof Some s) out.add(role(s.role()) + " " + filler(s.filler()));
        }
        if (atoms.size() == 1) out.add(0, "is " + atoms.get(0));
        if (atoms.size() > 1) out.add(0, "is at the same time " + list(atoms));
        return out.isEmpty() ? "exists" : String.join(", and that ", out);
    }

    private static String filler(Node n) {
        if (isTop(n)) return "something";
        if (n instanceof Atom a) return "some " + a.name();
        return "something that " + clauses(n);
    }

    private static String list(List<String> items) {
        return String.join(", ", items.subList(0, items.size() - 1)) + " and " + items.get(items.size() - 1);
    }

    /** hasUndergraduateDegreeFrom -> "has undergraduate degree from"; acronyms (UG) kept. */
    static String role(String camel) {
        StringBuilder out = new StringBuilder();
        for (String w : camel.split("(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")) {
            if (!out.isEmpty()) out.append(' ');
            boolean acronym = w.length() > 1 && w.equals(w.toUpperCase());
            out.append(acronym ? w : w.toLowerCase());
        }
        return out.toString();
    }

    private static Node parse(String s) {
        s = s.trim();
        while (wrapped(s)) s = s.substring(1, s.length() - 1).trim();
        List<String> conjuncts = splitTopLevel(s, " and ");
        if (conjuncts.size() > 1) {
            List<Node> parts = new ArrayList<>();
            for (String c : conjuncts) {
                Node p = parse(c);
                if (p instanceof And and) parts.addAll(and.parts());
                else parts.add(p);
            }
            return new And(parts);
        }
        List<String> some = splitTopLevel(s, " some ");
        if (some.size() > 1) {
            return new Some(some.get(0).trim(), parse(s.substring(some.get(0).length() + " some ".length())));
        }
        return new Atom(s);
    }

    private static boolean wrapped(String s) {
        if (!s.startsWith("(") || !s.endsWith(")")) return false;
        int depth = 0;
        for (int i = 0; i < s.length(); i++) {
            if (s.charAt(i) == '(') depth++;
            else if (s.charAt(i) == ')' && --depth == 0 && i < s.length() - 1) return false;
        }
        return true;
    }

    private static List<String> splitTopLevel(String s, String sep) {
        List<String> out = new ArrayList<>();
        int depth = 0, start = 0;
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c == '(') depth++;
            else if (c == ')') depth--;
            else if (depth == 0 && s.startsWith(sep, i)) {
                out.add(s.substring(start, i));
                start = i + sep.length();
                i = start - 1;
            }
        }
        out.add(s.substring(start));
        return out;
    }
}
