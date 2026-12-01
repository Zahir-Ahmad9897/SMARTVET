package org.smartvet.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/** Species gate decision and routing (same rules as smartvet/gate.py and tests/test_gate.py). */
class SpeciesTest {
    private val classes = listOf("cattle", "buffalo", "goat", "person")
    private val sMin = mapOf("cattle" to 0.5, "buffalo" to 0.5, "goat" to 0.5, "person" to 0.6)
    private val routes = mapOf("cattle" to "pack:cattle", "buffalo" to "pack:cattle:warn_buffalo", "goat" to "not_supported",
        "person" to "reject_not_animal", "unknown" to "reject_unknown")

    @Test fun closePhotoGetsItsClassAndFarPhotoIsUnknown() {
        assertEquals("cattle", Species.decide(floatArrayOf(5f, 1f, 0f, 0f), floatArrayOf(0.7f, 0.2f, 0.1f, 0.1f), classes, sMin))
        assertEquals("unknown", Species.decide(floatArrayOf(5f, 1f, 0f, 0f), floatArrayOf(0.49f, 0.9f, 0.9f, 0.9f), classes, sMin))
        assertEquals("person", Species.decide(floatArrayOf(0f, 1f, 0f, 9f), floatArrayOf(0.1f, 0.2f, 0.1f, 0.6f), classes, sMin))
        assertEquals("unknown", Species.decide(floatArrayOf(9f, 0f), floatArrayOf(0.9f, 0f), listOf("new_class", "cattle"), sMin))   // no cut-off = never accepted
    }

    @Test fun onlyCattleAndBuffaloReachTheDiseaseModel() {
        fun why(label: String) = Species.reason(Species.route(label, routes))
        assertNull(why("cattle")); assertNull(why("buffalo"))
        assertEquals("not_supported", why("goat"))
        assertEquals("not_animal", why("person")); assertEquals("not_animal", why("unknown")); assertEquals("not_animal", why("never_seen_label"))
        assertEquals("buffalo", Species.warning(Species.route("buffalo", routes))); assertNull(Species.warning("pack:cattle"))
        assertTrue(Species.goesTo("pack:cattle:warn_buffalo")); assertFalse(Species.goesTo("pack:goat"))
        assertEquals("not_supported", Species.reason("pack:goat"))       // a pack this app does not have
    }
}
