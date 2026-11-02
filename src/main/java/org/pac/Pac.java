package org.pac;
import org.semanticweb.owlapi.apibinding.OWLManager;
import org.semanticweb.owlapi.model.AxiomType;
import org.semanticweb.owlapi.model.OWLAxiom;
import org.semanticweb.owlapi.model.OWLClass;
import org.semanticweb.owlapi.model.OWLDataFactory;
import org.semanticweb.owlapi.model.OWLObjectProperty;
import org.semanticweb.owlapi.model.OWLOntology;
import org.semanticweb.owlapi.model.OWLOntologyCreationException;
import org.semanticweb.owlapi.model.OWLOntologyManager;
import org.semanticweb.owlapi.model.OWLSubClassOfAxiom;
import org.utility.PacloDataset;

import java.io.File;
import java.util.*;
import java.util.stream.Collectors;

public class Pac {

    private List<OWLClass> classes;
    private List<OWLObjectProperty> objectProperties;
    private Double epsilon;
    private Double delta;
    private Long numberOfSamples;
    private int seed = 0;
    public Double numberOfAxioms;
    private OWLDataFactory factory;

    private Long providedSamples = 0L;

    // A line a minute while candidates are examined, so a job killed between
    // checkpoints still shows how far into the budget it got.
    private static final long PROGRESS_INTERVAL_MS = 60_000L;
    private long lastProgressAt = System.currentTimeMillis();

    // ---- Sampling budget mode -------------------------------------------
    //
    // GLOBAL (the default, and what every experiment so far has run):
    // numberOfSamples is the total number of candidates the WHOLE run may
    // examine. providedSamples is never reset, so the run ends the first time
    // the pot is empty -- "No counterexample found, closing..." means the
    // budget ran out, not that a clean sweep happened.
    //
    // PER_ROUND: every equivalence query gets a fresh full Occam bound, which
    // is the standard reading of the (epsilon, delta) guarantee -- q i.i.d.
    // candidates drawn against a FIXED hypothesis, none of them a
    // counterexample. Termination then means a full fresh q draws all failed
    // against the current hypothesis, which is a strictly stronger claim and
    // is not guaranteed to be reachable. See MEETING-2026-08-18.md section 8.
    //
    // PACLO: upstream's growing per-round budget, q_i = callsToSamplingOracle(i)
    // for equivalence query i (paclo LearningFrameworkSubsumption.approximation()).
    // Small: 29 at i=1, 110 at i=100 for epsilon=0.1, delta=0.1.
    //
    // providedSamples keeps counting globally in every mode: it is what the
    // resume checkpoint stores (LaunchLearner.RunState), what the statistics
    // divide by, and what the sample cap below limits.
    public enum BudgetMode { GLOBAL, PER_ROUND, PACLO }

    /** Selects the mode. Unset or unrecognised means GLOBAL. */
    public static final String BUDGET_MODE_ENV = "EXACTLEARNER_BUDGET_MODE";

    private BudgetMode budgetMode = BudgetMode.GLOBAL;

    // Candidates examined since the last startRound(). Only consulted under
    // PER_ROUND; kept up to date in both modes so the two stay comparable in
    // the logs.
    private long roundSamples = 0L;

    // Equivalence-query index, 1-based after the first startRound(). Unused by
    // the two modes above; it is what a growing per-round budget would need
    // (see callsToSamplingOracle below), so startRound() maintains it now
    // rather than making that a second change later.
    private int round = 0;

    // Hard limit on candidates examined over the whole run, in every mode, so a
    // probing run under PER_ROUND or PACLO cannot run until walltime. 0 = none.
    private long sampleCap = 0L;

    public static BudgetMode budgetModeFromEnv() {
        String raw = System.getenv(BUDGET_MODE_ENV);
        if (raw == null || raw.isBlank()) {
            return BudgetMode.GLOBAL;
        }
        String value = raw.trim().toLowerCase(Locale.ROOT).replace('_', '-');
        return switch (value) {
            case "global" -> BudgetMode.GLOBAL;
            case "per-round", "perround", "round" -> BudgetMode.PER_ROUND;
            case "paclo" -> BudgetMode.PACLO;
            default -> {
                System.out.println("Ignoring " + BUDGET_MODE_ENV + "=" + raw
                        + " (expected \"global\", \"per-round\" or \"paclo\"), using global");
                yield BudgetMode.GLOBAL;
            }
        };
    }

    public void setBudgetMode(BudgetMode mode) {
        this.budgetMode = mode == null ? BudgetMode.GLOBAL : mode;
    }

    public BudgetMode getBudgetMode() {
        return budgetMode;
    }

    /** The sample cap, from this variable; unset or 0 means none. */
    public static final String SAMPLE_CAP_ENV = "EXACTLEARNER_MAX_SAMPLES";

    public static long sampleCapFromEnv() {
        String raw = System.getenv(SAMPLE_CAP_ENV);
        if (raw == null || raw.isBlank()) {
            return 0L;
        }
        try {
            return Math.max(Long.parseLong(raw.trim()), 0L);
        } catch (NumberFormatException e) {
            throw new IllegalArgumentException(SAMPLE_CAP_ENV + "=" + raw + " is not a whole number");
        }
    }

    public void setSampleCap(long cap) {
        this.sampleCap = Math.max(cap, 0L);
    }

    public long getSampleCap() {
        return sampleCap;
    }

    /** True once the run has examined as many candidates as the cap allows. */
    public boolean sampleCapReached() {
        return sampleCap > 0 && providedSamples >= sampleCap;
    }

    /**
     * Opens a new equivalence-query round. Under PER_ROUND and PACLO this hands
     * back a full budget; under GLOBAL it only advances the round index, leaving
     * the one shared pot alone.
     */
    public void startRound() {
        round++;
        roundSamples = 0L;
    }

    /**
     * Repeats the current round with a fresh budget of the same size, for
     * paclo's single retry after a sampler refresh. The round index stays, so
     * under PACLO the retry gets the same q_i, as upstream's does.
     */
    public void restartRound() {
        roundSamples = 0L;
    }

    /** For resume: the next startRound() then opens round `completed + 1`. */
    public void restoreRound(int completed) {
        round = Math.max(completed, 0);
    }

    public int getRound() {
        return round;
    }

    public long getRoundSamples() {
        return roundSamples;
    }

    /** The size of the budget in force: the run's pot, or this round's. */
    public long getBudgetSize() {
        return budgetMode == BudgetMode.PACLO ? callsToSamplingOracle(Math.max(round, 1)) : numberOfSamples;
    }

    /** Candidates examined against the budget currently in force. */
    public long getBudgetUsed() {
        return budgetMode == BudgetMode.GLOBAL ? providedSamples : roundSamples;
    }

    /** Whether one more candidate may be examined. */
    public boolean hasBudgetLeft() {
        return getBudgetUsed() < getBudgetSize() && !sampleCapReached();
    }

    /** How many more may be examined before the budget in force, or the cap, runs out. */
    public long getRemainingSamples() {
        long remaining = Math.max(getBudgetSize() - getBudgetUsed(), 0L);
        return sampleCap > 0 ? Math.min(remaining, Math.max(sampleCap - providedSamples, 0L)) : remaining;
    }

    public Pac(Set<OWLClass> classes, Set<OWLObjectProperty> objectProperties, Double epsilon, Double delta, Integer hypothesisSize, int seed) {
        // Alphabetically sort classes and then shuffle them using the seed to ensure reproducibility
        this.classes = new ArrayList<>(classes);
        this.objectProperties = new ArrayList<>(objectProperties);
        // getRandomStatement() draws index triples and rejects the ones that do
        // not form a statement. Two signatures make EVERY triple invalid, so that
        // rejection loop never exits: with no classes, nothing can fill the C
        // slot all three statement shapes need; with one class and no object
        // properties, the only shape left needs C different from both A and B
        // when there is a single class to go round. Neither throws or returns --
        // they spin at 100% CPU producing nothing -- so they are refused here,
        // where the numbers that caused it are still in hand.
        if (this.classes.isEmpty()
                || (this.classes.size() == 1 && this.objectProperties.isEmpty())) {
            throw new IllegalArgumentException(
                    "Cannot sample statements from " + this.classes.size() + " class(es) and "
                    + this.objectProperties.size() + " object propert(ies): no statement shape can"
                    + " be built from that signature, and getRandomStatement() would never return."
                    + " Needs at least 2 classes, or 1 class and 1 object property.");
        }
        this.epsilon = epsilon;
        this.delta = delta;
        double x = computeInstanceSpaceSize();
        this.numberOfSamples = Math.round((hypothesisSize*Math.log(x) - Math.log(delta)) / epsilon);
        this.numberOfAxioms = x;
        this.seed = seed;
        this.factory = OWLManager.getOWLDataFactory();

        Collections.sort(this.classes);
        Collections.sort(this.objectProperties);
        Collections.shuffle(this.classes, new Random(seed));
        Collections.shuffle(this.objectProperties, new Random(seed));
    }

    public double getEpsilon() {
        return epsilon;
    }

    public double getDelta() {
        return delta;
    }

    public long getNumberOfSamples() {
        return numberOfSamples;
    }

    public double getNumberOfProvidedSamples() {
        return providedSamples;
    }

    /**
     * Draws one uniformly random statement and spends one unit of the budget.
     *
     * NEVER RETURNS NULL, and there is no exhaustion state to reach. The method
     * keeps no record of what it has drawn -- `rand` is re-seeded from
     * seed + providedSamples on every call -- so it samples WITH REPLACEMENT from
     * a fixed space of computeInstanceSpaceSize() statements. Drawing the whole
     * budget removes nothing from that space; repeats are expected (a few dozen
     * over 19,304 draws on OWL2Bench) and simply hit the query cache. Callers
     * must not treat a return value as a completion signal: the budget is the
     * only thing that ends the loop.
     *
     * The rejection loop below therefore only ever spins on invalid index
     * triples, never on a shortage of statements. The two signatures for which
     * no triple is ever valid -- no classes, or one class and no object
     * properties -- are refused by the constructor, so the loop is guaranteed to
     * terminate for any Pac that exists.
     */
    public OWLSubClassOfAxiom getRandomStatement() {
        /*
          Pick up a random statement from the list of all possible statements with uniform probability.
          Use the seed and the current number of provided samples to ensure reproducibility.
          There are three types of statements:
          1. (A ∩ B) ⊑ C; (B can be equal to A, but C must be different)
          2. B ⊑ ∃R.A
          3. ∃R.A ⊑ B
          Generate 3 indices each for class and/or object property and use them to create a statement.
          If the indices generated an invalid statement, regenerate them until a valid statement is created.
          Increment the number of provided samples.
          Return the generated statement
         */
        Random rand = new Random(seed + providedSamples);
        int maxRange = classes.size() + objectProperties.size();
        int index1, index2, index3;
        OWLSubClassOfAxiom statement = null;
        while (statement == null) {
            index1 = rand.nextInt(maxRange);
            index2 = rand.nextInt(maxRange);
            index3 = rand.nextInt(maxRange);
            if (index1 < classes.size() && index2 < classes.size() && index3 < classes.size()) {
                if (index3 == index1 || index3 == index2) {
                    continue; // C must be different from A and B
                }
                statement = factory.getOWLSubClassOfAxiom(factory.getOWLObjectIntersectionOf(classes.get(index1), classes.get(index2)), classes.get(index3));
            } else if (index1 < classes.size() && index2 >= classes.size() && index3 < classes.size()) {
                statement = factory.getOWLSubClassOfAxiom(classes.get(index1), factory.getOWLObjectSomeValuesFrom(objectProperties.get(index2-classes.size()), classes.get(index3)));
            } else if (index1 >= classes.size() && index2 < classes.size() && index3 < classes.size()) {
                statement = factory.getOWLSubClassOfAxiom(factory.getOWLObjectSomeValuesFrom(objectProperties.get(index1 - classes.size()), classes.get(index2)), classes.get(index3));
            }
        }
        providedSamples++;
        roundSamples++;
        reportProgress();
        return statement;
    }

    // NEW METHOD (A-induced integration): exposes a way to advance the
    // providedSamples counter from outside this class. Ana's original design
    // only ever advances this counter internally, inside getRandomStatement()
    // (see "providedSamples++;" a few lines above) — every call to that method
    // draws one uniform-random sample AND consumes one unit of the PAC budget
    // in a single step. LaunchLLMLearnerAInduced.getCounterExample() bypasses
    // getRandomStatement() entirely (it draws candidates from
    // ABoxInducedSubsumptionSampler.sample() instead), so without this method
    // the PAC sample budget (numberOfSamples) would never be consumed and the
    // A-induced sampling loop would never terminate on its own.
    public void incrementProvidedSamples() {
        providedSamples++;
        roundSamples++;
        reportProgress();
    }

    private void reportProgress() {
        long now = System.currentTimeMillis();
        if (now - lastProgressAt < PROGRESS_INTERVAL_MS) {
            return;
        }
        lastProgressAt = now;
        System.out.println("PAC progress: sample " + providedSamples + "/" + numberOfSamples
                + (budgetMode == BudgetMode.GLOBAL ? "" : ", round " + round + ": " + roundSamples + "/" + getBudgetSize())
                + " wall=" + java.time.LocalDateTime.now().truncatedTo(java.time.temporal.ChronoUnit.SECONDS));
        System.out.println();   // set apart, like a counterexample block
    }

    // NEW METHOD (resume): restores the counter to where an interrupted run
    // left it. providedSamples is monotone for the whole run -- nothing resets
    // it per equivalence query -- so it is the entire PAC-side state a resumed
    // job has to carry over. Deliberately never decreases: a state file that
    // somehow lags the hypothesis must not hand budget back and let the same
    // samples be examined twice.
    public void restoreProvidedSamples(long samples) {
        if (samples > providedSamples) {
            providedSamples = samples;
        }
    }

    /**
     * Ported from paclo's LearningFrameworkSubsumption.callsToSamplingOracle().
     * Per-round sampling budget from Eq. 1 of Obiedkov & Sertkaya (2025):
     * q_i(epsilon,delta) = ceil(log_{1-epsilon}(delta/(i*(i+1))))
     * Grows with i (the round/equivalence-query index), unlike the flat
     * Occam-bound numberOfSamples computed once in the constructor above.
     *
     * The budget of BudgetMode.PACLO. Marcos's branch
     * paclo-stopping-condition-experiment found no counterexamples with it at
     * a measured ~1/275 hit rate; Mistral's is 1 in 260-1,700 (logs, 2026-10-05).
     *
     * i*(i+1) in double: as an int it overflows past i = 46,340.
     */
    public int callsToSamplingOracle(int i) {
        return (int) Math.ceil(Math.log(delta / ((double) i * (i + 1))) / Math.log(1 - epsilon));
    }

    /**
     * |X| in the budget: the EL normal-form statements A ⊓ B ⊑ C, B ⊑ ∃R.A and
     * ∃R.A ⊑ B that getRandomStatement() draws from. A and B are ordered and may
     * be equal, so A ⊑ C is the A = B case and each conjunction counts twice.
     *
     * TODO: an exhaustive enumeration of X would let us check this. The version
     * removed after 634f414 (OntologyManipulator.getAllPossibleAxiomsCombinationsOWL)
     * did not match: it took conjunctions over unordered distinct pairs.
     */
    public double computeInstanceSpaceSize() {
        var cn = this.classes.size();
        var rn = this.objectProperties.size();
        return cn*cn*(cn-1) + 2*(cn*cn*rn);
    }

    /**
     * h in the budget: the number of the target's SubClassOf and EquivalentClasses
     * axioms, 138 on the OWL2Bench target (121 + 17) for C1, C2 and C3 alike. It is
     * a count, not a size -- "Size of T" in the run statistics is a different
     * measure -- and each EquivalentClasses axiom counts once, however complex its
     * sides. Property axioms (SubObjectPropertyOf, EquivalentObjectProperties,
     * ObjectPropertyDomain) and DisjointClasses are left out because the learner
     * cannot learn them; counting them too gave h = 250 before commit b7b3a90
     * (2026-08-19).
     */
    public static int hypothesisSize(String ontologyFileName) {
        if (!new File(ontologyFileName).exists()) {
            throw new IllegalArgumentException("Ontology not found: " + ontologyFileName
                    + " -- PACLO datasets live in " + PacloDataset.DATA_DIR
                    + "/<dataset>/, which is gitignored: copy the folder in by hand.");
        }
        OWLOntologyManager manager = OWLManager.createOWLOntologyManager();
        OWLOntology ontology = null;
        try {
            ontology = manager.loadOntologyFromOntologyDocument(new File(ontologyFileName));
        } catch (OWLOntologyCreationException e) {
            throw new RuntimeException(e);
        }
        return learnableAxioms(ontology.getAxioms()).size();
    }

    private static Set<OWLAxiom> learnableAxioms(Set<OWLAxiom> axioms) {
        return axioms.stream().filter(axiom -> axiom.isOfType(AxiomType.SUBCLASS_OF)
                        || axiom.isOfType(AxiomType.EQUIVALENT_CLASSES))
                .collect(Collectors.toSet());
    }

}
