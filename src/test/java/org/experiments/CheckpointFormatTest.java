package org.experiments;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.semanticweb.owlapi.apibinding.OWLManager;
import org.semanticweb.owlapi.model.*;

import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * Checkpoints were Manchester syntax until 2026-10-26, whose writer silently drops
 * GCIs: a C2 per-round run held 628 axioms in memory and 69 in its file, and every
 * resume restarted from the 69.
 */
public class CheckpointFormatTest {

    @Test
    public void aCheckpointReloadsEveryAxiom(@TempDir Path tmp) throws Exception {
        LaunchLLMLearner launcher = new LaunchLLMLearner();
        OWLDataFactory f = LaunchLearner.myManager.getOWLDataFactory();
        OWLClass a = f.getOWLClass(IRI.create("http://x#A"));
        OWLClass b = f.getOWLClass(IRI.create("http://x#B"));
        OWLClass c = f.getOWLClass(IRI.create("http://x#C"));
        OWLObjectProperty r = f.getOWLObjectProperty(IRI.create("http://x#r"));
        launcher.hypothesisOntology = LaunchLearner.myManager.createOntology();
        LaunchLearner.myManager.addAxioms(launcher.hypothesisOntology, java.util.Set.of(
                f.getOWLSubClassOfAxiom(a, c),
                f.getOWLSubClassOfAxiom(f.getOWLObjectIntersectionOf(a, b), c),
                f.getOWLSubClassOfAxiom(f.getOWLObjectSomeValuesFrom(r, a), c)));
        launcher.hypoFile = tmp.resolve("hypothesis.owl").toFile();

        launcher.checkpointHypothesis(3);

        OWLOntology back = OWLManager.createOWLOntologyManager().loadOntologyFromOntologyDocument(launcher.hypoFile);
        assertEquals(launcher.hypothesisOntology.getLogicalAxioms(), back.getLogicalAxioms());
    }
}
