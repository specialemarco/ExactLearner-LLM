package org.sampler;

import org.junit.jupiter.api.Test;
import org.semanticweb.elk.owlapi.ElkReasonerFactory;
import org.semanticweb.owlapi.apibinding.OWLManager;
import org.semanticweb.owlapi.model.*;
import org.semanticweb.owlapi.reasoner.InferenceType;
import org.semanticweb.owlapi.reasoner.OWLReasoner;

import java.util.ArrayList;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * The sampler refresh of 2026-10-05: what it must be computed over, and that a
 * run which refreshed can still resume onto the exact stream.
 */
public class SamplerRefreshTest {

    private static final OWLDataFactory DF = OWLManager.getOWLDataFactory();

    private static OWLClass cls(String name) {
        return DF.getOWLClass(IRI.create("http://example.org/" + name));
    }

    /** x:A, y:B, z:A and B; no TBox, as in the PACLO initial ontologies. */
    private static OWLOntology abox() throws Exception {
        OWLOntology ont = OWLManager.createOWLOntologyManager().createOntology();
        for (String c : List.of("A", "B", "C")) {
            ont.add(DF.getOWLDeclarationAxiom(cls(c)));
        }
        ont.add(DF.getOWLClassAssertionAxiom(cls("A"), DF.getOWLNamedIndividual(IRI.create("http://example.org/x"))));
        ont.add(DF.getOWLClassAssertionAxiom(cls("B"), DF.getOWLNamedIndividual(IRI.create("http://example.org/y"))));
        ont.add(DF.getOWLClassAssertionAxiom(cls("A"), DF.getOWLNamedIndividual(IRI.create("http://example.org/z"))));
        ont.add(DF.getOWLClassAssertionAxiom(cls("B"), DF.getOWLNamedIndividual(IRI.create("http://example.org/z"))));
        return ont;
    }

    private static OWLReasoner reasoner(OWLOntology ont) {
        OWLReasoner r = new ElkReasonerFactory().createReasoner(ont);
        r.precomputeInferences(InferenceType.CLASS_HIERARCHY, InferenceType.CLASS_ASSERTIONS);
        return r;
    }

    private static ABoxInducedSubsumptionSampler sampler(long seed) throws Exception {
        Set<OWLClassExpression> baseSet = new LinkedHashSet<>(List.of(cls("A"), cls("B"), cls("C")));
        return new ABoxInducedSubsumptionSampler(baseSet, reasoner(abox()), DF, seed,
                ABoxInducedSubsumptionSampler.Weighting.WEIGHTED);
    }

    /** paclo's refresh: initial ontology plus the hypothesis, so A ⊑ C types x and z with C too. */
    @Test
    public void aRefreshOverTheABoxAndHypothesisAddsInferredTypes() throws Exception {
        ABoxInducedSubsumptionSampler sampler = sampler(0);
        assertEquals(4.0 / 3, sampler.meanTypesPerTypedIndividual(), 1e-9);

        OWLOntology combined = abox();
        combined.add(DF.getOWLSubClassOfAxiom(cls("A"), cls("C")));
        sampler.update_sampler(reasoner(combined), false);

        assertEquals(3, sampler.typedIndividualCount());
        assertEquals(6.0 / 3, sampler.meanTypesPerTypedIndividual(), 1e-9);
    }

    /** debug-verify-v2's refresh: the hypothesis has no ABox, so nobody keeps a type. */
    @Test
    public void aRefreshOverTheHypothesisAloneTypesNoOne() throws Exception {
        ABoxInducedSubsumptionSampler sampler = sampler(0);
        OWLOntology hypothesis = OWLManager.createOWLOntologyManager().createOntology();
        hypothesis.add(DF.getOWLSubClassOfAxiom(cls("A"), cls("C")));

        sampler.update_sampler(reasoner(hypothesis), false);

        assertEquals(0, sampler.typedIndividualCount());
    }

    @Test
    public void aRestoredStreamContinuesExactlyWhereItWasSaved() throws Exception {
        ABoxInducedSubsumptionSampler original = sampler(7);
        for (int i = 0; i < 50; i++) {
            original.sample();
        }
        String state = original.randomState();
        List<OWLSubClassOfAxiom> expected = draw(original, 20);

        ABoxInducedSubsumptionSampler resumed = sampler(7);
        resumed.restoreRandomState(state, 50);

        assertEquals(expected, draw(resumed, 20));
        assertEquals(70, resumed.getDraws());
    }

    private static List<OWLSubClassOfAxiom> draw(ABoxInducedSubsumptionSampler sampler, int n) {
        List<OWLSubClassOfAxiom> out = new ArrayList<>();
        for (int i = 0; i < n; i++) {
            out.add(sampler.sample());
        }
        return out;
    }
}
