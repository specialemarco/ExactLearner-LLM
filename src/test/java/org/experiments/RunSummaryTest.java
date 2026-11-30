package org.experiments;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import org.evaluation.Evaluation;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Files;
import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.*;

public class RunSummaryTest {

    @Test
    public void writesValidAtomicJsonWithMetricsAndEscaping(@TempDir Path tmp) throws Exception {
        Path out = tmp.resolve("nested").resolve("summary-12345.json");
        RunSummary summary = new RunSummary(out);
        summary.put("job_id", "12345")
                .put("model", "mistral")
                .put("epsilon", 0.1)
                .put("precomp", false)
                .put("seed", 3)
                .put("error", "line1\n\"quoted\"\\path")
                .put("nan_guard", Double.NaN)
                .setMetrics("metrics", new Evaluation.Result(0.95, 0.72, 0.91, 0.68, 105, 25, 81L))
                .setStatus("done")
                .flush();

        assertTrue(Files.isRegularFile(out));
        JsonNode node = new ObjectMapper().readTree(Files.readString(out));
        assertEquals(1, node.get("schema_version").asInt());
        assertEquals("done", node.get("status").asText());
        assertEquals("12345", node.get("job_id").asText());
        assertEquals("mistral", node.get("model").asText());
        assertEquals(0.1, node.get("epsilon").asDouble(), 1e-9);
        assertFalse(node.get("precomp").asBoolean());
        assertEquals(3, node.get("seed").asInt());
        assertEquals("line1\n\"quoted\"\\path", node.get("error").asText());
        assertTrue(node.get("nan_guard").isNull());
        assertEquals(0.95, node.get("metrics").get("macro_precision").asDouble(), 1e-9);
        assertEquals(0.68, node.get("metrics").get("micro_recall").asDouble(), 1e-9);
        assertEquals(105, node.get("metrics").get("classes_with_instances").asInt());
        assertNotNull(node.get("updated_at").asText());
    }

    @Test
    public void disabledSummaryIsNoOp() {
        RunSummary summary = new RunSummary(null);
        assertFalse(summary.isEnabled());
        assertDoesNotThrow(() -> summary.put("model", "mistral").flush());
    }
}
