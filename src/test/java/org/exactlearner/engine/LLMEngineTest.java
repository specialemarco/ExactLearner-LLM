package org.exactlearner.engine;

import org.junit.jupiter.api.Test;
import org.semanticweb.owlapi.apibinding.OWLManager;
import org.semanticweb.owlapi.model.*;

import static org.hamcrest.MatcherAssert.assertThat;
import static org.hamcrest.Matchers.*;

/**
 * How LLMEngine turns an axiom into LLM queries, with DummyWorkloadManager
 * standing in for the model: it records each query and answers by a rule.
 */
public class LLMEngineTest {
    private final OWLOntologyManager man = OWLManager.createOWLOntologyManager();

    // A EquivalentTo B is asked as two queries, A SubClassOf B and B SubClassOf A.
    @Test
    public void testSplitEquivalentInEntailed() throws OWLOntologyCreationException {
        OWLDataFactory df = man.getOWLDataFactory();

        OWLClassExpression a = df.getOWLClass(IRI.create("A"));
        OWLClassExpression b = df.getOWLClass(IRI.create("B"));

        OWLAxiom axiom = df.getOWLEquivalentClassesAxiom(a, b);
        DummyWorkloadManager dummy = new DummyWorkloadManager();

        LLMEngine engine = new LLMEngine(man.createOntology(), man, dummy);
        engine.entailed(axiom);

        assertThat(dummy.getQueries(), hasSize(2));
        assertThat(dummy.getQueries(), contains(
                "A SubClassOf B",
                "B SubClassOf A"
        ));
    }

    // A SubClassOf B and C is asked as A SubClassOf B and A SubClassOf C.
    @Test
    public void testSplitAxiomInEntailed() throws OWLOntologyCreationException {
        OWLDataFactory df = man.getOWLDataFactory();

        OWLClassExpression a = df.getOWLClass(IRI.create("A"));
        OWLClassExpression b = df.getOWLClass(IRI.create("B"));
        OWLClassExpression c = df.getOWLClass(IRI.create("C"));

        OWLClassExpression expression = df.getOWLObjectIntersectionOf(b, c);
        OWLAxiom axiom = df.getOWLSubClassOfAxiom(a, expression);
        DummyWorkloadManager dummy = new DummyWorkloadManager();

        LLMEngine engine = new LLMEngine(man.createOntology(), man, dummy);
        engine.entailed(axiom);

        assertThat(dummy.getQueries(), hasSize(2));
        assertThat(dummy.getQueries(), contains(
                "A SubClassOf B",
                "A SubClassOf C"
        ));
    }

    // The split axiom is entailed only if the model says yes to every part.
    @Test
    public void testSplitAxiomResponseEntailed() throws OWLOntologyCreationException {
        OWLDataFactory df = man.getOWLDataFactory();

        OWLClassExpression a = df.getOWLClass(IRI.create("A"));
        OWLClassExpression b = df.getOWLClass(IRI.create("B"));
        OWLClassExpression c = df.getOWLClass(IRI.create("C"));

        OWLClassExpression expression = df.getOWLObjectIntersectionOf(b, c);
        OWLAxiom axiom = df.getOWLSubClassOfAxiom(a, expression);

        DummyWorkloadManager dummy = new DummyWorkloadManager(s -> false);
        LLMEngine engine = new LLMEngine(man.createOntology(), man, dummy);

        assertThat(engine.entailed(axiom), is(false));

        dummy = new DummyWorkloadManager(s -> s.equals("A SubClassOf B"));
        engine = new LLMEngine(man.createOntology(), man, dummy);

        assertThat(engine.entailed(axiom), is(false));

        dummy = new DummyWorkloadManager(s -> s.equals("A SubClassOf B") || s.equals("A SubClassOf C"));
        engine = new LLMEngine(man.createOntology(), man, dummy);

        assertThat(engine.entailed(axiom), is(true));
    }

    // queryFormat nlp-statement, as precomputation asks it and with complex sides.
    @Test
    public void testStatementWording() {
        assertThat(NLPLLMEngine.asStatement("Student", "Person"), is("Every Student is a Person."));
        assertThat(NLPLLMEngine.asStatement("Lecturer", "Employee"), is("Every Lecturer is an Employee."));
        assertThat(NLPLLMEngine.asStatement("something that hasPart some Wheel", "Vehicle"),
                is("Everything that hasPart some Wheel is a Vehicle."));
        assertThat(NLPLLMEngine.asStatement("Car", "something that hasPart some Wheel"),
                is("Every Car is something that hasPart some Wheel."));
    }

    // Class pairs must stay byte-identical to nlp-statement: same cache entries, same precomputation.
    @Test
    public void testStatement2MatchesStatementOnClassPairs() {
        assertThat(NLPLLMEngine.statement2("Student SubClassOf Person"), is(NLPLLMEngine.asStatement("Student", "Person")));
        assertThat(NLPLLMEngine.statement2("Lecturer SubClassOf Employee"), is("Every Lecturer is an Employee."));
        assertThat(NLPLLMEngine.statement2("Music SubClassOf Thing"), is(NLPLLMEngine.asStatement("Music", "Thing")));
    }

    @Test
    public void testStatement2ComplexWording() {
        assertThat(NLPLLMEngine.statement2("Thing SubClassOf hasFaculty some (Man and Specification)"),
                is("Everything without exception is something that has faculty something that is at the same time a Man and a Specification."));
        assertThat(NLPLLMEngine.statement2("takesCourse some Thing SubClassOf Course"),
                is("Everything that takes course something is a Course."));
        assertThat(NLPLLMEngine.statement2("Car SubClassOf hasPart some Wheel"),
                is("Every Car is something that has part some Wheel."));
        assertThat(NLPLLMEngine.statement2("Student and UGCourse SubClassOf UGStudent"),
                is("Everything that is at the same time a Student and an UGCourse is an UGStudent."));
        // v1 split this on the first " and ", inside the parentheses.
        assertThat(NLPLLMEngine.statement2("(likes some (Sports and Game)) and Man SubClassOf SportsFan"),
                is("Everything that is a Man, and that likes something that is at the same time a Sports and a Game is a SportsFan."));
        assertThat(NLPLLMEngine.statement2("Thing SubClassOf (hasHead some Thing) and (isPartOf some (A and B and C))"),
                is("Everything without exception is something that has head something, and that is part of something that is at the same time an A, a B and a C."));
    }

    @Test
    public void testRoleWords() {
        assertThat(NLPLLMEngine.role("hasUndergraduateDegreeFrom"), is("has undergraduate degree from"));
        assertThat(NLPLLMEngine.role("hasUGProgram"), is("has UG program"));
        assertThat(NLPLLMEngine.role("likes"), is("likes"));
    }
}
