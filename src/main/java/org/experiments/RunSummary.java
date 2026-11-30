package org.experiments;

import org.evaluation.Evaluation;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.AtomicMoveNotSupportedException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.time.Instant;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Writes a compact, machine-readable JSON summary for a run when
 * EXACTLEARNER_SUMMARY_FILE is set (e.g. logs/<model>/<arm>/<config>/summary-<jobid>.json).
 *
 * Written atomically (temp file + rename) at startup, after precomputation, on
 * every checkpoint, on walltime shutdown, and on completion so monitoring and
 * analysis scripts never have to regex-parse raw stdout logs for new runs.
 * Zero external JSON dependencies to stay immune to classpath/version drift.
 */
public class RunSummary {

    public static final String SUMMARY_FILE_ENV = "EXACTLEARNER_SUMMARY_FILE";
    public static final String CODE_VERSION_ENV = "EXACTLEARNER_CODE_VERSION";
    public static final String ARM_ENV = "EXACTLEARNER_ARM";
    public static final int SCHEMA_VERSION = 1;

    private final Path outputPath;
    private final Map<String, Object> fields = new LinkedHashMap<>();

    public RunSummary(Path outputPath) {
        this.outputPath = outputPath;
        fields.put("schema_version", SCHEMA_VERSION);
        fields.put("status", "running");
    }

    /** Returns a RunSummary bound to EXACTLEARNER_SUMMARY_FILE, or a no-op instance when unset. */
    public static RunSummary fromEnv() {
        String raw = System.getenv(SUMMARY_FILE_ENV);
        if (raw == null || raw.isBlank()) {
            return new RunSummary(null);
        }
        return new RunSummary(Path.of(raw.trim()));
    }

    public boolean isEnabled() {
        return outputPath != null;
    }

    public Path outputPath() {
        return outputPath;
    }

    public synchronized RunSummary put(String key, Object value) {
        fields.put(key, value);
        return this;
    }

    public synchronized RunSummary setStatus(String status) {
        fields.put("status", status);
        return this;
    }

    public synchronized RunSummary setMetrics(String key, Evaluation.Result result) {
        if (result == null) {
            return this;
        }
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("macro_precision", result.macroPrecision());
        m.put("macro_recall", result.macroRecall());
        m.put("micro_precision", result.microPrecision());
        m.put("micro_recall", result.microRecall());
        m.put("classes_with_instances", result.classesWithInstances());
        m.put("classes_without_instances", result.classesWithoutInstances());
        m.put("evaluation_time_ms", result.evaluationTimeMs());
        fields.put(key, m);
        return this;
    }

    public synchronized String toJson() {
        fields.put("updated_at", Instant.now().toString());
        StringBuilder sb = new StringBuilder(512);
        writeObject(sb, fields, 0);
        sb.append('\n');
        return sb.toString();
    }

    /** Atomically writes the current summary JSON to disk; best-effort (never aborts a run). */
    public synchronized void flush() {
        if (outputPath == null) {
            return;
        }
        try {
            Path parent = outputPath.getParent();
            if (parent != null) {
                Files.createDirectories(parent);
            }
            Path tmp = outputPath.resolveSibling(
                    outputPath.getFileName().toString() + ".tmp-" + ProcessHandle.current().pid());
            Files.writeString(tmp, toJson(), StandardCharsets.UTF_8);
            try {
                Files.move(tmp, outputPath, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
            } catch (AtomicMoveNotSupportedException e) {
                Files.move(tmp, outputPath, StandardCopyOption.REPLACE_EXISTING);
            }
        } catch (IOException e) {
            System.out.println("Could not write run summary " + outputPath + ": " + e.getMessage());
        }
    }

    @SuppressWarnings("unchecked")
    private static void writeValue(StringBuilder sb, Object value, int indent) {
        if (value == null) {
            sb.append("null");
        } else if (value instanceof Boolean || value instanceof Integer || value instanceof Long) {
            sb.append(value);
        } else if (value instanceof Double d) {
            sb.append(Double.isFinite(d) ? d : "null");
        } else if (value instanceof Float f) {
            sb.append(Float.isFinite(f) ? f : "null");
        } else if (value instanceof Number n) {
            sb.append(n);
        } else if (value instanceof Map<?, ?> map) {
            writeObject(sb, (Map<String, Object>) map, indent);
        } else {
            writeString(sb, value.toString());
        }
    }

    private static void writeObject(StringBuilder sb, Map<String, Object> map, int indent) {
        sb.append("{\n");
        int i = 0;
        int size = map.size();
        for (Map.Entry<String, Object> entry : map.entrySet()) {
            indent(sb, indent + 2);
            writeString(sb, entry.getKey());
            sb.append(": ");
            writeValue(sb, entry.getValue(), indent + 2);
            if (++i < size) {
                sb.append(',');
            }
            sb.append('\n');
        }
        indent(sb, indent);
        sb.append('}');
    }

    private static void indent(StringBuilder sb, int spaces) {
        for (int i = 0; i < spaces; i++) {
            sb.append(' ');
        }
    }

    private static void writeString(StringBuilder sb, String s) {
        sb.append('"');
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            switch (c) {
                case '"' -> sb.append("\\\"");
                case '\\' -> sb.append("\\\\");
                case '\b' -> sb.append("\\b");
                case '\f' -> sb.append("\\f");
                case '\n' -> sb.append("\\n");
                case '\r' -> sb.append("\\r");
                case '\t' -> sb.append("\\t");
                default -> {
                    if (c < 0x20) {
                        sb.append(String.format("\\u%04x", (int) c));
                    } else {
                        sb.append(c);
                    }
                }
            }
        }
        sb.append('"');
    }
}
