package org.pac;

import org.junit.jupiter.api.Test;
import org.semanticweb.owlapi.apibinding.OWLManager;
import org.semanticweb.owlapi.model.IRI;
import org.semanticweb.owlapi.model.OWLClass;
import org.semanticweb.owlapi.model.OWLDataFactory;
import org.semanticweb.owlapi.model.OWLObjectProperty;

import java.util.LinkedHashSet;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** BudgetMode.PACLO and the sample cap, added 2026-10-05. */
public class PacloBudgetTest {

    /** epsilon 0.2, delta 0.1: q_1 = 14, q_2 = 19, q_6 = 28. */
    private static Pac smallPac() {
        OWLDataFactory df = OWLManager.getOWLDataFactory();
        Set<OWLClass> classes = new LinkedHashSet<>();
        for (int i = 0; i < 4; i++) {
            classes.add(df.getOWLClass(IRI.create("http://example.org/C" + i)));
        }
        Set<OWLObjectProperty> roles = new LinkedHashSet<>();
        roles.add(df.getOWLObjectProperty(IRI.create("http://example.org/r")));
        return new Pac(classes, roles, 0.2, 0.1, 2, 0);
    }

    private static long spendRound(Pac pac) {
        long spent = 0;
        while (pac.hasBudgetLeft()) {
            pac.incrementProvidedSamples();
            spent++;
        }
        return spent;
    }

    @Test
    public void eachRoundGetsPaclosQi() {
        Pac pac = smallPac();
        pac.setBudgetMode(Pac.BudgetMode.PACLO);

        pac.startRound();
        assertEquals(14, spendRound(pac));
        pac.startRound();
        assertEquals(19, spendRound(pac));
        assertEquals(33, (long) pac.getNumberOfProvidedSamples(), "the run's counter keeps counting");
    }

    /** paclo retries the failed round once, with the same q_i. */
    @Test
    public void aRestartedRoundGetsTheSameQi() {
        Pac pac = smallPac();
        pac.setBudgetMode(Pac.BudgetMode.PACLO);
        pac.startRound();
        pac.startRound();
        spendRound(pac);

        pac.restartRound();

        assertEquals(2, pac.getRound());
        assertEquals(19, spendRound(pac));
    }

    @Test
    public void aResumedRunContinuesTheRoundIndex() {
        Pac pac = smallPac();
        pac.setBudgetMode(Pac.BudgetMode.PACLO);
        pac.restoreRound(5);

        pac.startRound();

        assertEquals(6, pac.getRound());
        assertEquals(28, pac.getRemainingSamples());
    }

    @Test
    public void qiDoesNotOverflowForLargeRounds() {
        Pac pac = smallPac();
        assertTrue(pac.callsToSamplingOracle(100_000) > pac.callsToSamplingOracle(1_000));
    }

    @Test
    public void theCapStopsTheRunInEveryMode() {
        for (Pac.BudgetMode mode : Pac.BudgetMode.values()) {
            Pac pac = smallPac();
            pac.setBudgetMode(mode);
            pac.setSampleCap(25);

            for (int round = 0; round < 10; round++) {
                pac.startRound();
                assertTrue(pac.getRemainingSamples() <= 25 - (long) pac.getNumberOfProvidedSamples(), mode.name());
                spendRound(pac);
            }

            assertEquals(25, (long) pac.getNumberOfProvidedSamples(), mode.name());
            assertTrue(pac.sampleCapReached(), mode.name());
            assertFalse(pac.hasBudgetLeft(), mode.name());
        }
    }

    @Test
    public void noCapLeavesTheBudgetAlone() {
        Pac pac = smallPac();
        pac.startRound();
        assertEquals(pac.getNumberOfSamples(), spendRound(pac));
        assertFalse(pac.sampleCapReached());
    }
}
