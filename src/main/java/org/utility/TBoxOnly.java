package org.utility;

import org.semanticweb.owlapi.apibinding.OWLManager;
import org.semanticweb.owlapi.model.IRI;
import org.semanticweb.owlapi.model.OWLOntology;
import org.semanticweb.owlapi.model.OWLOntologyManager;
import org.semanticweb.owlapi.model.parameters.Imports;

import java.io.File;

/**
 * Copies a hypothesis without its ABox. In precomputation runs the evaluation after
 * precomputation adds the expert ABox to the live hypothesis (~50k assertions), and
 * the saved file keeps them.
 *
 *   TBoxOnly <in.owl> <out.owl>
 */
public class TBoxOnly {

    public static void main(String[] args) throws Exception {
        OWLOntologyManager manager = OWLManager.createOWLOntologyManager();
        OWLOntology ontology = manager.loadOntologyFromOntologyDocument(new File(args[0]));
        manager.removeAxioms(ontology, ontology.getABoxAxioms(Imports.EXCLUDED));
        File out = new File(args[1]);
        out.getParentFile().mkdirs();
        manager.saveOntology(ontology, manager.getOntologyFormat(ontology), IRI.create(out));
        System.out.println(args[1] + ": " + ontology.getLogicalAxiomCount() + " logical axioms");
    }
}
