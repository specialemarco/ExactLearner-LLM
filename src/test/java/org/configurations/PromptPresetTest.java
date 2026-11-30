package org.configurations;

import org.junit.jupiter.api.Test;
import org.utility.YAMLConfigLoader;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Pins byte-for-byte equality between PromptPreset and the existing owl2bench
 * YAML configs so `prompt=` overrides hit the exact same SQLite cache keys.
 */
public class PromptPresetTest {

    private static final String CFG_DIR = "src/main/java/org/configurations/experiments/owl2bench/";

    @Test
    public void everyPresetMatchesItsYamlConfigExactly() {
        YAMLConfigLoader loader = new YAMLConfigLoader();
        for (String name : PromptPreset.names()) {
            Configuration yamlCfg = loader.getConfig(CFG_DIR + "c2-" + name + ".yml", Configuration.class);
            PromptPreset.Spec preset = PromptPreset.resolve(name);
            assertNotNull(preset, name);
            assertEquals(yamlCfg.getQueryFormat(), preset.queryFormat(), "queryFormat mismatch for " + name);
            assertEquals(yamlCfg.getSystem(), preset.system(), "system prompt mismatch for " + name);
        }
    }

    @Test
    public void unknownPresetThrowsHelpfulError() {
        IllegalArgumentException ex = assertThrows(IllegalArgumentException.class,
                () -> PromptPreset.resolve("nonexistent-prompt"));
        assertTrue(ex.getMessage().contains("nlp-advanced"));
    }
}
