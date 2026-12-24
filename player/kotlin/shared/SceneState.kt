package dev.pilivr.zipplayer

enum class EdgeMode(val code: Int, val label: String) {
    GLASS(0, "玻璃框"), FADE(1, "渐隐");
    companion object {
        fun fromCode(code: Int): EdgeMode = entries.firstOrNull { it.code == code } ?: FADE
    }
}

enum class StereoFormat(val code: Int, val label: String) {
    AUTO(0, "自动 3D"), MONO_2D(1, "2D 原画"), FULL_SBS(2, "Full-SBS"), HALF_SBS(3, "Half-SBS"), OU(4, "上下 3D");
    companion object {
        fun fromCode(code: Int): StereoFormat = entries.firstOrNull { it.code == code } ?: AUTO
    }
}

enum class AppMode { HOME, BROWSE, THEATER_DUAL, THEATER_SINGLE, FOCUS, DISPLAY, CALIBRATION }

data class ScrollAnchor(val scrollY: Int = 0, val anchorId: String = "", val rowOffset: Int = 0)

data class TheaterState(
    val active: Boolean = false,
    val playlistOpen: Boolean = true,
    val dockVisible: Boolean = true,
    val focusMode: Boolean = false,
    val settingsOpen: Boolean = false,
    val queue: List<Video> = emptyList(),
    val currentId: String = "",
    val playlistScrollY: Int = 0
)

data class SceneSnapshot(
    val mode: AppMode,
    val filmVisible: Boolean,
    val playlistVisible: Boolean,
    val dockVisible: Boolean,
    val settingsVisible: Boolean = false,
    val coverFit: Boolean,
    val edgeMode: EdgeMode,
    val fadeStrength: Float,
    val theater: TheaterState
)

data class UiSize(val w: Int, val h: Int)

interface UiNode {
    val key: String
    val visible: Boolean
    val interactive: Boolean
    val box: Box
    fun measure(maxW: Int, maxH: Int): UiSize
    fun render(canvas: Surface2D, outHits: MutableList<Hit>)
}

/** Places, draws and registers hit bounds from the exact same resolved Box. */
class LayoutScope(
    val canvas: Surface2D,
    private val offsetX: Int = 0,
    private val offsetY: Int = 0,
    private val sharedHits: MutableList<Hit> = mutableListOf()
) {
    val hits: List<Hit> get() = sharedHits
    private val placed = mutableListOf<UiNode>()

    fun child(x: Int, y: Int): LayoutScope = LayoutScope(canvas, offsetX + x, offsetY + y, sharedHits)

    fun add(
        key: String,
        box: Box,
        visible: Boolean = true,
        primary: Boolean = false,
        onClick: (() -> Unit)? = null,
        draw: (Surface2D, Box) -> Unit = { _, _ -> }
    ): UiNode {
        val resolved = Box(box.x + offsetX, box.y + offsetY, box.w, box.h)
        val node = object : UiNode {
            override val key: String = key
            override val visible: Boolean = visible
            override val interactive: Boolean = onClick != null
            override val box: Box = resolved
            override fun measure(maxW: Int, maxH: Int): UiSize =
                UiSize(minOf(maxW, resolved.w), minOf(maxH, resolved.h))
            override fun render(canvas: Surface2D, outHits: MutableList<Hit>) {
                if (!visible) return
                draw(canvas, resolved)
                if (onClick != null) outHits.add(Hit(key, resolved, primary, onClick))
            }
        }
        placed.add(node)
        node.render(canvas, sharedHits)
        return node
    }
}

class ScrollMemory(private val capacity: Int = 64) {
    private val anchors = LinkedHashMap<String, ScrollAnchor>()

    @Synchronized fun save(key: String, anchor: ScrollAnchor) {
        if (key.isEmpty()) return
        anchors.remove(key)
        anchors[key] = anchor
        while (anchors.size > capacity) anchors.remove(anchors.keys.first())
    }

    @Synchronized fun get(key: String): ScrollAnchor? = anchors[key]
    @Synchronized fun restore(key: String, fallback: Int = 0): Int = anchors[key]?.scrollY ?: fallback
    @Synchronized fun remove(key: String) { anchors.remove(key) }
    @Synchronized fun clear() { anchors.clear() }
    @Synchronized fun keys(): Set<String> = LinkedHashSet(anchors.keys)
}
