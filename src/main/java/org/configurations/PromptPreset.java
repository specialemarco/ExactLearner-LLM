package org.configurations;

import java.util.Locale;
import java.util.Map;
import java.util.Set;

/**
 * Named (queryFormat, system prompt) presets matching the owl2bench YAML configs
 * byte-for-byte, so experiments can vary the prompt via EXACTLEARNER_PROMPT
 * (or `prompt=` in scripts/submit.sh) without duplicating YAML files.
 *
 * Byte-for-byte equality with the YAML configs is pinned by PromptPresetTest
 * because the SQLite query cache keys on the exact system prompt string.
 */
public final class PromptPreset {

    public record Spec(String name, String queryFormat, String system) {}

    private static final String SIMPLE_SYSTEM = "Answer with only True or False.";

    private static final String ADVANCED_SYSTEM =
            "You need to classify the following statements as True or False. The statement will be provided in either Manchester OWL syntax or natural language. Strictly follow these guidelines:\n"
            + "  1. answer with only True or False;\n"
            + "  2. entities with has part relation are not in a subclass relation;\n"
            + "  3. take a deep breath before answering;\n"
            + "  4. if you are unsure about the classification, answer with False.";

    private static final String NOFALSE_SYSTEM =
            "You need to classify the following statements as True or False. The statement will be provided in either Manchester OWL syntax or natural language. Strictly follow these guidelines:\n"
            + "  1. answer with only True or False;\n"
            + "  2. entities with has part relation are not in a subclass relation;\n"
            + "  3. take a deep breath before answering;";

    private static final Map<String, Spec> PRESETS = Map.of(
            "nlp-advanced",        new Spec("nlp-advanced",        "nlp",           ADVANCED_SYSTEM),
            "nlp-simple",          new Spec("nlp-simple",          "nlp",           SIMPLE_SYSTEM),
            "nlp-nofalse",         new Spec("nlp-nofalse",         "nlp",           NOFALSE_SYSTEM),
            "nlp-statement",       new Spec("nlp-statement",       "nlp-statement", ADVANCED_SYSTEM),
            "nlp-statement2",      new Spec("nlp-statement2",      "nlp-statement2", ADVANCED_SYSTEM),
            "manchester-advanced", new Spec("manchester-advanced", "manchester",    ADVANCED_SYSTEM),
            "manchester-simple",   new Spec("manchester-simple",   "manchester",    SIMPLE_SYSTEM)
    );

    private PromptPreset() {}

    public static Set<String> names() {
        return PRESETS.keySet();
    }

    public static Spec resolve(String name) {
        if (name == null || name.isBlank()) {
            return null;
        }
        String key = name.trim().toLowerCase(Locale.ROOT);
        Spec spec = PRESETS.get(key);
        if (spec == null) {
            throw new IllegalArgumentException(
                    "Unknown prompt preset '" + name + "'. Expected one of: "
                    + String.join(", ", PRESETS.keySet().stream().sorted().toList()));
        }
        return spec;
    }
}
