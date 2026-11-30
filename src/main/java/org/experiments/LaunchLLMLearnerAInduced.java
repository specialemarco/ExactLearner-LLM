package org.experiments;

import org.apache.logging.log4j.Level;
import org.apache.logging.log4j.LogManager;
import org.pac.Pac;
import org.sampler.ABoxInducedSubsumptionSampler;
import org.utility.PacloDataset;
import org.semanticweb.owlapi.apibinding.OWLManager;
import org.semanticweb.elk.owlapi.ElkReasonerFactory;
import org.semanticweb.owlapi.model.*;
import org.semanticweb.owlapi.reasoner.InferenceType;
import org.semanticweb.owlapi.reasoner.OWLReasoner;

import java.util.ArrayList;
import java.util.LinkedHashSet;
import java.util.List;
import org.exactlearner.engine.LLMEngine;
import org.experiments.logger.Cache;
import org.experiments.workload.BatchPrewarmer;

/**
 * The A-induced arm: the candidate axioms in the equivalence-query loop come
 * from ABoxInducedSubsumptionSampler, which draws them grounded in the ABox of
 * the OWL2Bench ontology, rather than from the uniform PAC sampler. That single
 * substitution is what this class is for. Which of the sampler's two premise
 * draws it uses -- weighted or unweighted -- is EXACTLEARNER_SAMPLER, the axis
 * added 2026-09-07; see LaunchLLMLearner.SAMPLER_ENV. Everything downstream of it -- the
 * entailment checks, getCounterExampleSubClassOf(), Learner.decompose() -- is
 * inherited untouched, and so are run(), the loop itself and the resume path.
 *
 * What else lives here: the counterexample bookkeeping the evaluation reports,
 * and the batched candidate prefetch. The PACLO dataset the sampler draws from is
 * the parent's, so the evaluation reuses it rather than rebuilding it, and the
 * BaseSet-aware output filenames are the parent's too -- that collision belongs
 * to the dataset, not to this arm. Precomputation and evaluation are flags on
 * LaunchLLMLearner, not subclasses -- see the axes comment there.
 */
public class LaunchLLMLearnerAInduced extends LaunchLLMLearner {

    // The ABox-induced sampler. Left null until the first call to
    // getCounterExample(), then lazily initialized by initAboxSampler()
    // (because it depends on files — initialOntology.owl, baseSet — that
    // live alongside the target ontology, only known once setup() has run).
    private ABoxInducedSubsumptionSampler aboxSampler = null;

    // Counterexamples accepted during this (ontology, model) run; reset in
    // beforeModelRun() and reported at evaluation time.
    private int counterExampleCount = 0;

    // PAC sample index of the previous counterexample, so each one can report
    // what it cost in candidates rather than only that it happened.
    private long samplesAtLastCounterExample = 0;

    // The counterexample whose hypothesis the sampler's weights were last
    // refreshed against; -1 while they are still the initial K0 ones.
    private int refreshedAt = -1;

    // Candidates the hypothesis already entailed, which the refresh is meant to
    // make rarer. Each still costs a model query: entT is asked regardless.
    private long hEntailedCandidates = 0;
    private long examinedThisJob = 0;

    /**
     * Position of the sampler's random stream, recorded in every checkpoint so
     * a resumed run can replay to it. See LaunchLearner.RunState.
     */
    @Override
    protected long samplerDraws() {
        return aboxSampler == null ? 0L : aboxSampler.getDraws();
    }

    // Precomputation absorbs the easy atomic subsumptions before the loop starts,
    // so turning it off (EXACTLEARNER_PRECOMP unset or false) is what
    // isolates what the A-induced sampler finds by itself.

    // Batched candidate evaluation. Turned off for the rest of the model's run
    // if anything about the batch path is unavailable, so a broken batch
    // endpoint degrades to the one-at-a-time loop rather than failing a run
    // that would otherwise have completed.
    private boolean batchedLoopDisabled = false;

    /**
     * sampler=pac is still honoured here, falling through to the inherited
     * uniform loop, so a hand-run java invocation cannot contradict the variable.
     */
    @Override
    protected SamplerArm defaultSamplerArm() {
        return SamplerArm.WEIGHTED;
    }

    private ABoxInducedSubsumptionSampler.Weighting samplerWeighting() {
        return samplerArm() == SamplerArm.UNWEIGHTED
                ? ABoxInducedSubsumptionSampler.Weighting.UNWEIGHTED
                : ABoxInducedSubsumptionSampler.Weighting.WEIGHTED;
    }

    public static void main(String[] args) {
        LogManager.getRootLogger().atLevel(Level.OFF);
        new LaunchLLMLearnerAInduced().run(args);
    }

    // ---- Arm configuration ------------------------------------------------
    // The loop, the resume path and the run() scaffolding all live in
    // LaunchLLMLearner now. This class supplies only what makes the arm
    // A-induced: the sampler (getCounterExample below), the sampler's stream
    // position on resume, and these hooks.

    /** Evaluation defaults on for this arm; args[1]="false" still turns it off. */
    {
        evaluateAfterRun = true;
    }

    /** " (A-induced)" stays exactly that: every log so far carries it. */
    @Override
    protected String experimentLabel() {
        switch (samplerArm()) {
            case PAC:        return " (uniform PAC, via the A-induced launcher)";
            case UNWEIGHTED: return " (A-induced, unweighted)";
            default:         return " (A-induced)";
        }
    }

    /**
     * Drops everything held over from the previous iteration of run()'s loops.
     * The batch flag belongs here too: a batch path that was unavailable for one
     * model says nothing about the next.
     */
    @Override
    protected void beforeModelRun() {
        aboxSampler = null;
        counterExampleCount = 0;
        samplesAtLastCounterExample = 0;
        refreshedAt = -1;
        hEntailedCandidates = 0;
        examinedThisJob = 0;
        batchedLoopDisabled = false;
    }

    /** This arm has never printed average stats; pinned by LauncherFlagMatrixTest. */
    @Override
    protected boolean shouldPrintAverageStats() {
        return false;
    }

    /** Null with refresh off, so those checkpoints stay exactly as before. */
    @Override
    protected String samplerRandomState() {
        return samplerRefresh() == SamplerRefresh.OFF || aboxSampler == null ? null : aboxSampler.randomState();
    }

    @Override
    protected int samplerRefreshedAt() {
        return refreshedAt;
    }

    /**
     * Puts the sampler back where the checkpoint left it. Without a saved stream
     * (refresh off, or a checkpoint from before 2026-10-05) the draws are
     * replayed, which is exact because the weights never changed. With one, the
     * weights are rebuilt from the hypothesis they were last refreshed against
     * and the stream is restored directly.
     */
    @Override
    protected void restoreSamplerPosition(RunState state) throws Exception {
        if (aboxSampler == null) {
            initAboxSampler();
        }
        if (aboxSampler == null) {
            return;
        }
        if (state.samplerRandom == null) {
            aboxSampler.fastForwardTo(state.samplerDraws);
            return;
        }
        if (state.samplerRefreshedAt >= 0) {
            // The loaded hypothesis is the checkpoint's; older weights (refreshed
            // after a failed round, then a counterexample later) need that
            // round's hypothesis, which the trajectory folder still holds.
            OWLOntology basis = hypothesisOntology;
            if (state.samplerRefreshedAt != state.counterExamples) {
                java.io.File snapshot = trajectorySnapshot(state.samplerRefreshedAt);
                if (snapshot == null || !snapshot.isFile()) {
                    throw new IllegalStateException("Cannot resume exactly: the sampler was refreshed against"
                            + " the hypothesis after counterexample " + state.samplerRefreshedAt
                            + ", and " + snapshot + " is missing. Start the run afresh.");
                }
                basis = OWLManager.createOWLOntologyManager().loadOntologyFromOntologyDocument(snapshot);
            }
            updateSamplerFrom(basis);
            refreshedAt = state.samplerRefreshedAt;
        }
        aboxSampler.restoreRandomState(state.samplerRandom, state.samplerDraws);
        System.out.println("  sampler restored: weights refreshed at counterexample " + state.samplerRefreshedAt
                + ", stream at draw " + state.samplerDraws);
    }

    /**
     * paclo's update: an ELK reasoner over the initial ontology (its ABox
     * injected) plus the hypothesis's axioms, minus any concluding owl:Nothing,
     * then update_sampler(reasoner, false) -- premise-side types only, the
     * conclusion weights stay K0's. paclo LearningFrameworkSubsumption.java
     * L164-176. Not over the hypothesis alone, as debug-verify-v2 did: it has
     * no ABox, so every individual would come back untyped.
     */
    @Override
    protected boolean refreshSampler(int counterExamples, String reason) {
        try {
            if (aboxSampler == null) {
                initAboxSampler();
                if (aboxSampler == null) {
                    return false;
                }
            }
            long start = System.currentTimeMillis();
            int typedBefore = aboxSampler.typedIndividualCount();
            double typesBefore = aboxSampler.meanTypesPerTypedIndividual();
            if (counterExamples == 0) {
                // No checkpoint holds the hypothesis before the first counterexample.
                saveTrajectorySnapshot(0);
            }
            updateSamplerFrom(hypothesisOntology);
            refreshedAt = counterExamples;
            System.out.printf("Sampler refreshed (%s): typed individuals %d -> %d, mean types %.2f -> %.2f,"
                            + " H-entailed candidates so far %d of %d, %.1f s%n",
                    reason, typedBefore, aboxSampler.typedIndividualCount(), typesBefore,
                    aboxSampler.meanTypesPerTypedIndividual(), hEntailedCandidates,
                    examinedThisJob, (System.currentTimeMillis() - start) / 1000.0);
            return true;
        } catch (Throwable t) {
            // The run goes on with the weights it had; refreshedAt still says which.
            System.out.println("Sampler refresh failed (" + reason + "), keeping the previous weights: " + t);
            return false;
        }
    }

    private void updateSamplerFrom(OWLOntology hypothesis) throws Exception {
        OWLOntology combined = OWLManager.createOWLOntologyManager().createOntology();
        combined.add(pacloDataset().initialOntology().getAxioms());
        OWLClass nothing = OWLManager.getOWLDataFactory().getOWLNothing();
        hypothesis.logicalAxioms()
                .filter(ax -> !(ax instanceof OWLSubClassOfAxiom sub && sub.getSuperClass().equals(nothing)))
                .forEach(combined::add);
        OWLReasoner reasoner = new ElkReasonerFactory().createReasoner(combined);
        try {
            reasoner.precomputeInferences(InferenceType.CLASS_HIERARCHY, InferenceType.CLASS_ASSERTIONS);
            aboxSampler.update_sampler(reasoner, false);
        } finally {
            reasoner.dispose();
        }
    }


    /** Additionally restores this arm's own per-counterexample bookkeeping. */
    @Override
    protected int restoreFromCheckpoint(Pac pac) throws Exception {
        int resumed = super.restoreFromCheckpoint(pac);
        if (resumed > 0) {
            samplesAtLastCounterExample = (long) pac.getNumberOfProvidedSamples();
            counterExampleCount = resumed;
        }
        return resumed;
    }

    /**
     * Where the sampler substitution happens. Against the inherited uniform loop:
     *
     *   BEFORE (uniform PAC): OWLSubClassOfAxiom ax = pac.getRandomStatement();
     *   AFTER  (A-induced):   OWLSubClassOfAxiom ax = aboxSampler.sample();
     *
     * Everything else -- spending the budget, entH/entT, calling
     * getCounterExampleSubClassOf() on a genuine counterexample -- is unchanged.
     *
     * The sampler is built on first call. When initialOntology.owl and baseSet
     * are not beside the target ontology this is not a PACLO dataset, and the
     * loop falls back to uniform PAC sampling, so the class stays usable on the
     * small ontologies too.
     */
    @Override
    protected OWLSubClassOfAxiom getCounterExample(Pac pac) throws Exception {
        if (samplerArm() == SamplerArm.PAC) {
            return super.getCounterExample(pac);
        }
        if (aboxSampler == null) {
            initAboxSampler();
            if (aboxSampler == null) {
                System.out.println("A-induced setup not available for this ontology \u2014 falling back to uniform PAC");
                runSummary.put("fallback_uniform_pac", true).flush();
                return super.getCounterExample(pac);
            }
        }


        // The budget is Pac's: the run's pot (GLOBAL), a full Occam bound per
        // round (PER_ROUND) or paclo's q_i (PACLO), any of them under the
        // optional sample cap. hasBudgetLeft() answers for all of them.
        //
        // The weights are K0's unless EXACTLEARNER_SAMPLER_REFRESH is set; the
        // refresh itself (refreshSampler) and the retry after a failed round
        // live in LaunchLLMLearner.runLearner(). A refresh changes how many
        // random draws a sample() takes, so such runs checkpoint the stream
        // itself rather than relying on fastForwardTo().
        int batchSize = batchedLoopSize();

        while (pac.hasBudgetLeft()) {
            // Draw a block of candidates and fetch their answers in ONE call, so
            // the GPU sees batchSize prompts instead of one. Purely a transport
            // change: the examination loop below is the original sequential one,
            // and every answer it needs was just written into the cache the
            // engine reads. C2's measured hit rate is ~1 in 32 -- about one
            // block -- so a block is usually, not almost always, fully spent.
            // (The older 1-in-264 figure divided by total requests, which
            // counted decompose()'s membership queries; see MEETING section 8.)
            List<OWLSubClassOfAxiom> block = drawBlock(batchSize, pac);
            if (block.isEmpty()) return null;
            prefetchAnswers(block);

            for (OWLSubClassOfAxiom selectedAxiom : block) {
                if (!pac.hasBudgetLeft()) {
                    return null;
                }
                // getRandomStatement() advances the budget internally; this loop
                // bypasses it for aboxSampler.sample(), so it has to spend the
                // budget itself or the loop would never terminate.
                //
                // Only candidates actually EXAMINED count. Whatever is left in
                // the block after a counterexample is discarded unexamined, so
                // batched and sequential runs spend the budget identically and
                // stay comparable; the discarded answers stay cached anyway.
                pac.incrementProvidedSamples();
                examinedThisJob++;
                boolean entH = elQueryEngineForH.entailed(selectedAxiom);
                if (entH) {
                    hEntailedCandidates++;
                }
                boolean entT = llmQueryEngineForT.entailed(selectedAxiom);
                if (!entH && entT) {
                    counterExampleCount++;
                    long samples = (long) pac.getNumberOfProvidedSamples();
                    // The speculation figures are cumulative and go on this line
                    // because a timed-out job never reaches an end-of-run
                    // report -- four runs in a row have died at walltime.
                    System.out.println("Counterexample " + counterExampleCount
                            + " at sample " + samples
                            + " (+" + (samples - samplesAtLastCounterExample) + " since the last one), "
                            + learner.speculationSummary()
                            + " wall=" + wallClock());
                    samplesAtLastCounterExample = samples;
                    return getCounterExampleSubClassOf(selectedAxiom);
                }
            }
        }
        return null;
    }

    /**
     * Batch size for the loop above, from EXACTLEARNER_BATCH_SIZE. 1 means the
     * loop behaves exactly as before, one candidate and one query at a time.
     */
    private int batchedLoopSize() {
        if (batchedLoopDisabled) {
            return 1;
        }
        int configured = BatchPrewarmer.batchSizeFromEnv();
        return configured > 1 ? configured : 1;
    }

    /** Draws up to batchSize candidates, never more than the remaining PAC budget. */
    private List<OWLSubClassOfAxiom> drawBlock(int batchSize, Pac pac) {
        // Whichever budget is in force: the run-long pot under GLOBAL, this
        // equivalence query's own under PER_ROUND. Never overdraw it, or a
        // block would examine candidates the loop is no longer allowed to.
        long remaining = pac.getRemainingSamples();
        int want = (int) Math.min(Math.max(batchSize, 1), remaining);
        List<OWLSubClassOfAxiom> block = new ArrayList<>(want);
        for (int i = 0; i < want; i++) {
            OWLSubClassOfAxiom axiom = aboxSampler.sample();
            //if (axiom == null) break;   // sampler exhausted
            block.add(axiom);
        }
        return block;
    }

    /**
     * Asks the batch endpoint for every answer in the block that is not cached
     * yet, and stores the results. Deliberately best-effort: on any failure the
     * loop simply queries one at a time, which is correct, only slower.
     *
     * queryFor() is valid here because A-induced conclusions are single base-set
     * concepts, never intersections. If the engine did ask something different,
     * that query would just miss the cache and be issued normally.
     */
    private void prefetchAnswers(List<OWLSubClassOfAxiom> block) {
        if (batchedLoopDisabled || block.size() < 2) return;
        if (!(llmQueryEngineForT instanceof LLMEngine engine)) {
            batchedLoopDisabled = true;
            return;
        }
        Cache cache = currentCache();
        if (cache == null) {
            batchedLoopDisabled = true;
            return;
        }
        try {
            // LinkedHashSet: a block can draw the same axiom twice, and asking
            // for it twice in one batch would waste a slot.
            LinkedHashSet<String> pending = new LinkedHashSet<>();
            for (OWLSubClassOfAxiom axiom : block) {
                String query = engine.queryFor(axiom);
                if (cache.resultString(query) == null) {
                    pending.add(query);
                }
            }
            if (!pending.isEmpty()) {
                BatchPrewarmer.fetchAndCache(cache, system, new ArrayList<>(pending), pending.size());
            }
        } catch (Throwable t) {
            System.out.println("A-induced batch prefetch failed, continuing sequentially: " + t);
            batchedLoopDisabled = true;
        }
    }

    /**
     * Builds the sampler for the current target ontology, once per run, on the
     * first getCounterExample(). Leaves it null when loadBeside() finds no
     * PACLO dataset beside the target, which is the fallback signal.
     *
     * Throws, rather than falling back, when the dataset is there but no
     * individual carries a base-set type -- see checkSamplerIsUsable().
     */
    private void initAboxSampler() throws Exception {
        // Reached under PAC only via restoreSamplerPosition(), whose checkpointed
        // draw count is 0 for that arm anyway.
        if (samplerArm() == SamplerArm.PAC) {
            return;
        }
        PacloDataset dataset = pacloDataset();
        if (dataset == null) {
            return;
        }
        long seed = seed();
        aboxSampler = new ABoxInducedSubsumptionSampler(
                dataset.baseSet(), dataset.initialReasoner(), OWLManager.getOWLDataFactory(),
                seed, samplerWeighting());
        checkSamplerIsUsable(dataset);
        // One line that answers both "which arm ran" and "which base set", so
        // neither has to be inferred from where other lines sit in the log. The
        // "PACLO dataset" line above is printed by whichever arm loads the
        // dataset; this one prints only for A-induced, and only once the sampler
        // is built and has passed the check above.
        // Both counts: the arms draw from different populations, so either one
        // alone misreports the other.
        System.out.println("A-induced sampler ready: " + aboxSampler.weighting()
                + " premise draw over " + aboxSampler.premisePopulationSize() + " individuals"
                + " (" + aboxSampler.typedIndividualCount() + " typed of "
                + aboxSampler.instanceUniverseSize() + " in the signature)"
                + ", baseSet " + dataset.baseSet().size() + ", seed " + seed
                + " (" + SEED_ENV + ")");
    }

    /**
     * Refuses to run A-induced sampling that cannot be A-induced.
     *
     * With no individual carrying a base-set type, samplePremise() has nothing to
     * draw from and returns the empty premise, so every single candidate becomes
     * `owl:Thing SubClassOf X`. That failure is silent and it does not look like
     * a failure: a few hundred distinct queries, everything after them a cache
     * hit, the whole budget spent in minutes, no counterexamples, and a clean
     * "No counterexample found, closing..." at the end. It reads exactly like a
     * hypothesis that converged.
     *
     * Deliberately NOT the uniform-PAC fallback that a missing dataset takes.
     * The dataset being present means A-induced sampling was what was asked for,
     * and quietly running a different experiment for 24 hours is the specific
     * outcome HPC-RUNBOOK.md warns about. Better to lose the allocation in the
     * first minute with a message naming the cause.
     */
    private void checkSamplerIsUsable(PacloDataset dataset) {
        if (aboxSampler.hasIndividuals()) {
            return;
        }
        aboxSampler = null;
        throw new IllegalStateException(
                "A-induced sampling is impossible for " + dataset.directory() + ": no individual has"
                + " a base-set type, so every candidate would be owl:Thing SubClassOf X."
                + " The \"PACLO dataset\" line above reports how many individuals were typed --"
                + " 0 there means the ABox injection or the baseSet is wrong for this dataset,"
                + " not that the run is finished. Fix the dataset rather than rerunning.");
    }

    /**
     * Reports what the loop cost before the inherited evaluation runs. Overrides
     * the phase-aware method: overriding the no-arg one would silently stop
     * printing, since both calls arrive here.
     */
    @Override
    protected org.evaluation.Evaluation.Result evaluateWithBaris(String phase) throws Exception {
        System.out.println("Counterexamples found during this run: " + counterExampleCount);
        System.out.println("Candidates the hypothesis already entailed: " + hEntailedCandidates
                + " of " + examinedThisJob + " examined in this job");
        return super.evaluateWithBaris(phase);
    }
}
