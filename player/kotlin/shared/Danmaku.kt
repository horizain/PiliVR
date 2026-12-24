package dev.pilivr.zipplayer

import java.io.ByteArrayInputStream
import java.util.zip.GZIPInputStream
import java.util.zip.Inflater
import java.util.zip.InflaterInputStream

data class DanmakuItem(
    val timeMs: Long,
    val text: String,
    val mode: Int = 1,
    val color: Int = 0xFFFFFF,
    val fontSize: Int = 25,
    val id: Long = 0L
)

data class DanmakuConfig(
    val enabled: Boolean = true,
    val area: Float = 0.50f,
    val fontScale: Float = 1.0f,
    val alpha: Float = 0.85f,
    val speed: Float = 1.0f
)

data class ActiveDanmaku(
    val item: DanmakuItem,
    val x: Float,
    val y: Float,
    val fontPx: Float,
    val alpha: Float,
    val widthPx: Float
)

object DanmakuParser {
    fun parseSegSo(bytes: ByteArray): List<DanmakuItem> {
        val out = ArrayList<DanmakuItem>()
        try {
            var pos = 0
            while (pos < bytes.size) {
                val tagRes = readVarint(bytes, pos) ?: break
                pos = tagRes.second
                val field = (tagRes.first ushr 3).toInt()
                val wire = (tagRes.first and 7L).toInt()
                if (field == 1 && wire == 2) {
                    val lenRes = readVarint(bytes, pos) ?: break
                    val len = lenRes.first
                    pos = lenRes.second
                    if (len < 0L || len > Int.MAX_VALUE || pos + len > bytes.size) break
                    parseElem(bytes, pos, pos + len.toInt())?.let { out.add(it) }
                    pos += len.toInt()
                } else {
                    pos = skipField(bytes, pos, wire) ?: break
                }
            }
        } catch (_: Exception) {
        }
        return out.filter { it.text.isNotBlank() && it.mode in 1..5 }
            .map { if (it.text.length > 80) it.copy(text = it.text.take(80)) else it }
            .sortedBy { it.timeMs }
    }

    private fun parseElem(bytes: ByteArray, start: Int, end: Int): DanmakuItem? {
        var pos = start
        var id = 0L
        var progress = 0L
        var mode = 1
        var fontSize = 25
        var color = 0xFFFFFF
        var text = ""
        try {
            while (pos < end) {
                val tagRes = readVarint(bytes, pos, end) ?: return null
                pos = tagRes.second
                val field = (tagRes.first ushr 3).toInt()
                val wire = (tagRes.first and 7L).toInt()
                when (field) {
                    1 -> if (wire == 0) {
                        val r = readVarint(bytes, pos, end) ?: return null
                        id = r.first; pos = r.second
                    } else pos = skipField(bytes, pos, wire, end) ?: return null
                    2 -> if (wire == 0) {
                        val r = readVarint(bytes, pos, end) ?: return null
                        progress = r.first; pos = r.second
                    } else pos = skipField(bytes, pos, wire, end) ?: return null
                    3 -> if (wire == 0) {
                        val r = readVarint(bytes, pos, end) ?: return null
                        mode = r.first.toInt(); pos = r.second
                    } else pos = skipField(bytes, pos, wire, end) ?: return null
                    4 -> if (wire == 0) {
                        val r = readVarint(bytes, pos, end) ?: return null
                        fontSize = r.first.toInt(); pos = r.second
                    } else pos = skipField(bytes, pos, wire, end) ?: return null
                    5 -> if (wire == 0) {
                        val r = readVarint(bytes, pos, end) ?: return null
                        color = r.first.toInt() and 0xFFFFFF; pos = r.second
                    } else pos = skipField(bytes, pos, wire, end) ?: return null
                    7 -> if (wire == 2) {
                        val r = readVarint(bytes, pos, end) ?: return null
                        val len = r.first
                        pos = r.second
                        if (len < 0L || pos + len > end) return null
                        text = String(bytes, pos, len.toInt(), Charsets.UTF_8)
                        pos += len.toInt()
                    } else pos = skipField(bytes, pos, wire, end) ?: return null
                    else -> pos = skipField(bytes, pos, wire, end) ?: return null
                }
            }
        } catch (_: Exception) {
            return null
        }
        return DanmakuItem(progress, text, mode, color, if (fontSize > 0) fontSize else 25, id)
    }

    private fun readVarint(bytes: ByteArray, pos: Int, end: Int = bytes.size): Pair<Long, Int>? {
        var result = 0L
        var shift = 0
        var p = pos
        while (p < end && shift < 64) {
            val b = bytes[p].toInt() and 0xFF
            result = result or ((b and 0x7F).toLong() shl shift)
            p++
            if (b and 0x80 == 0) return Pair(result, p)
            shift += 7
        }
        return null
    }

    private fun skipField(bytes: ByteArray, pos: Int, wire: Int, end: Int = bytes.size): Int? {
        return when (wire) {
            0 -> readVarint(bytes, pos, end)?.second
            1 -> if (pos + 8 <= end) pos + 8 else null
            2 -> {
                val r = readVarint(bytes, pos, end) ?: return null
                val len = r.first
                if (len < 0L || r.second + len > end) null else (r.second + len).toInt()
            }
            5 -> if (pos + 4 <= end) pos + 4 else null
            else -> null
        }
    }

    fun parseListXml(bytes: ByteArray): List<DanmakuItem> {
        if (bytes.isEmpty()) return emptyList()
        val text = decodeXmlBytes(bytes) ?: return emptyList()
        val out = ArrayList<DanmakuItem>()
        val regex = Regex("<d\\s+p=[\"']([^\"']*)[\"'][^>]*>(.*?)</d>", setOf(RegexOption.DOT_MATCHES_ALL, RegexOption.IGNORE_CASE))
        for (m in regex.findAll(text)) {
            val parts = m.groupValues[1].split(",")
            if (parts.isEmpty()) continue
            val timeSec = parts[0].trim().toDoubleOrNull() ?: continue
            val mode = parts.getOrNull(1)?.trim()?.toIntOrNull() ?: 1
            val fontSize = parts.getOrNull(2)?.trim()?.toIntOrNull() ?: 25
            val color = (parts.getOrNull(3)?.trim()?.toIntOrNull() ?: 0xFFFFFF) and 0xFFFFFF
            if (mode !in 1..5) continue
            val content = decodeEntities(m.groupValues[2]).trim()
            if (content.isBlank()) continue
            out.add(DanmakuItem((timeSec * 1000.0).toLong(), content.take(80), mode, color, fontSize))
        }
        return out.sortedBy { it.timeMs }
    }

    private fun decodeXmlBytes(bytes: ByteArray): String? {
        val b0 = bytes[0].toInt() and 0xFF
        val b1 = bytes.getOrElse(1) { 0 }.toInt() and 0xFF
        val isGzip = b0 == 0x1F && b1 == 0x8B
        val isZlib = !isGzip && b0 == 0x78 && ((b0 shl 8) or b1) % 31 == 0
        val head = String(bytes, 0, minOf(bytes.size, 64), Charsets.UTF_8).trimStart('\uFEFF', ' ', '\n', '\r', '\t')
        if (!isGzip && !isZlib && head.startsWith("<")) {
            return String(bytes, Charsets.UTF_8)
        }
        val attempts = ArrayList<() -> ByteArray>()
        if (isGzip) attempts.add {
            GZIPInputStream(ByteArrayInputStream(bytes)).use { it.readBytes() }
        }
        if (isZlib) attempts.add {
            InflaterInputStream(ByteArrayInputStream(bytes), Inflater(false)).use { it.readBytes() }
        }
        attempts.add {
            InflaterInputStream(ByteArrayInputStream(bytes), Inflater(true)).use { it.readBytes() }
        }
        attempts.add { bytes }
        for (a in attempts) {
            try {
                val decoded = a()
                if (decoded.isNotEmpty()) return String(decoded, Charsets.UTF_8)
            } catch (_: Exception) {
            }
        }
        return null
    }

    private fun decodeEntities(s: String): String {
        var out = s
        out = Regex("&#x([0-9a-fA-F]+);").replace(out) { m ->
            m.groupValues[1].toIntOrNull(16)?.let { String(Character.toChars(it)) } ?: m.value
        }
        out = Regex("&#(\\d+);").replace(out) { m ->
            m.groupValues[1].toIntOrNull()?.let { String(Character.toChars(it)) } ?: m.value
        }
        return out.replace("&lt;", "<")
            .replace("&gt;", ">")
            .replace("&quot;", "\"")
            .replace("&#39;", "'")
            .replace("&apos;", "'")
            .replace("&amp;", "&")
    }
}

class DanmakuEngine {
    private class Tracked(
        val item: DanmakuItem,
        val track: Int,
        val fixed: Boolean,
        val startMs: Long,
        val durationMs: Long,
        val widthPx: Float,
        val fontPx: Float
    )

    private val segments = HashMap<Int, List<DanmakuItem>>()
    private var allItems: List<DanmakuItem> = emptyList()
    private var cursor = 0
    private val liveQueue = ArrayDeque<DanmakuItem>()
    private val active = ArrayList<Tracked>()
    private var lastStepMs: Long? = null
    private var nextVodTimeMs: Long = Long.MIN_VALUE

    companion object {
        const val SEGMENT_MS = 360_000L

        fun previewSamples(): List<DanmakuItem> {
            val base = 340_000L
            return listOf(
                DanmakuItem(base + 100, "前排围观！", 1, 0xFFFFFF),
                DanmakuItem(base + 350, "这个画面太震撼了", 1, 0xFF6B6B, 28),
                DanmakuItem(base + 700, "高能预警！！！", 5, 0xFFE066, 26),
                DanmakuItem(base + 1100, "23333333333", 1, 0x66D9E8),
                DanmakuItem(base + 1500, "泪目了家人们", 4, 0xFFFFFF, 26),
                DanmakuItem(base + 1900, "弹幕护体 (ง •̀_•́)ง", 1, 0xB197FC),
                DanmakuItem(base + 2300, "绝美舞台！！！", 1, 0xFF8CC6),
                DanmakuItem(base + 2800, "再来亿遍", 1, 0x8CE99A),
                DanmakuItem(base + 3300, "awsl 太好看了", 5, 0x74C0FC, 24),
                DanmakuItem(base + 3800, "神仙画质 +1", 1, 0xFFFFFF, 25),
                DanmakuItem(base + 4300, "前排留名", 4, 0xFFD43B, 25),
                DanmakuItem(base + 4800, "这段直接封神", 1, 0xFFA94D, 27),
                DanmakuItem(base + 5300, "合影打卡 2026", 1, 0x63E6BE, 25),
                DanmakuItem(base + 5800, "视觉盛宴没跑了", 1, 0xFFFFFF, 25)
            )
        }
    }

    private fun estimateWidthDefault(text: String, fontPx: Float): Float = estimateWidth(text, fontPx)

    fun estimateWidth(text: String, fontPx: Float): Float {
        var w = 0f
        for (ch in text) {
            w += if (ch.code < 128) 0.56f * fontPx else 1.0f * fontPx
        }
        return w
    }

    @Synchronized
    fun reset() {
        segments.clear()
        allItems = emptyList()
        cursor = 0
        liveQueue.clear()
        active.clear()
        lastStepMs = null
        nextVodTimeMs = Long.MIN_VALUE
    }

    @Synchronized
    fun hasSegment(segIndex: Int): Boolean = segments.containsKey(segIndex)

    @Synchronized
    fun loadSegment(segIndex: Int, items: List<DanmakuItem>) {
        val anchorMs = when {
            cursor < allItems.size -> allItems[cursor].timeMs
            lastStepMs != null -> lastStepMs!!
            nextVodTimeMs != Long.MIN_VALUE -> nextVodTimeMs
            else -> Long.MIN_VALUE
        }
        segments[segIndex] = items.sortedBy { it.timeMs }
        allItems = segments.values.flatten().sortedBy { it.timeMs }
        cursor = if (anchorMs == Long.MIN_VALUE) 0
            else allItems.indexOfFirst { it.timeMs >= anchorMs }.let { if (it < 0) allItems.size else it }
    }

    @Synchronized
    fun pushLive(item: DanmakuItem, nowMs: Long) {
        if (item.text.isBlank()) return
        liveQueue.addLast(item.copy(timeMs = nowMs))
        while (liveQueue.size > 240) liveQueue.removeFirst()
    }

    @Synchronized
    fun seek(timeMs: Long) {
        active.clear()
        cursor = allItems.indexOfFirst { it.timeMs >= timeMs }.let { if (it < 0) allItems.size else it }
        nextVodTimeMs = timeMs
        lastStepMs = timeMs
    }

    @Synchronized
    fun step(
        timeMs: Long,
        canvasW: Int,
        canvasH: Int,
        config: DanmakuConfig,
        measureWidth: (String, Float) -> Float = { s, px -> estimateWidthDefault(s, px) }
    ): List<ActiveDanmaku> {
        if (!config.enabled) return emptyList()
        val last = lastStepMs
        if (last != null && timeMs < last - 500L) {
            active.clear()
            cursor = allItems.indexOfFirst { it.timeMs >= timeMs }.let { if (it < 0) allItems.size else it }
            nextVodTimeMs = timeMs
        }
        lastStepMs = timeMs

        val rowH = (32f * config.fontScale).coerceIn(22f, 52f) + 8f
        val maxTracks = ((canvasH * config.area.coerceIn(0.25f, 1.0f)) / rowH).toInt().coerceAtLeast(2)
        val scrollDurMs = (8200f / config.speed.coerceIn(0.5f, 2.0f)).toLong()
        val alpha = config.alpha.coerceIn(0f, 1f)

        active.removeAll { timeMs - it.startMs >= it.durationMs }

        while (liveQueue.isNotEmpty()) {
            val item = liveQueue.removeFirst()
            trySpawn(item, timeMs, timeMs, canvasW, maxTracks, scrollDurMs, config, measureWidth)
        }

        while (cursor < allItems.size && allItems[cursor].timeMs <= timeMs) {
            val item = allItems[cursor++]
            val dur = if (item.mode == 4 || item.mode == 5) 4000L else scrollDurMs
            if (timeMs - item.timeMs < dur) {
                trySpawn(item, item.timeMs, timeMs, canvasW, maxTracks, scrollDurMs, config, measureWidth)
            }
        }

        active.removeAll { timeMs - it.startMs >= it.durationMs }
        val out = ArrayList<ActiveDanmaku>(active.size)
        for (t in active) {
            val elapsed = (timeMs - t.startMs).coerceAtLeast(0L)
            val x = if (t.fixed) {
                (canvasW - t.widthPx) / 2f
            } else {
                val p = (elapsed.toFloat() / t.durationMs).coerceIn(0f, 1f)
                canvasW - (canvasW + t.widthPx) * p
            }
            val y = t.track * rowH + (rowH - t.fontPx) / 2f + t.fontPx * 0.85f
            out.add(ActiveDanmaku(t.item, x, y, t.fontPx, alpha, t.widthPx))
        }
        return out
    }

    private fun trySpawn(
        item: DanmakuItem,
        startMs: Long,
        nowMs: Long,
        canvasW: Int,
        maxTracks: Int,
        scrollDurMs: Long,
        config: DanmakuConfig,
        measureWidth: (String, Float) -> Float
    ) {
        val currentActive = active.count { nowMs - it.startMs < it.durationMs }
        if (currentActive >= 48) return
        val fontPx = (item.fontSize.coerceIn(10, 64).toFloat() * config.fontScale).coerceIn(8f, 96f)
        val widthPx = measureWidth(item.text, fontPx).coerceAtLeast(1f)
        val mode = item.mode

        if (mode == 4 || mode == 5) {
            val tracks = if (mode == 5) (0 until maxTracks) else (maxTracks - 1 downTo 0)
            for (t in tracks) {
                if (active.none { it.track == t && nowMs - it.startMs < it.durationMs }) {
                    active.add(Tracked(item, t, true, startMs, 4000L, widthPx, fontPx))
                    return
                }
            }
            return
        }

        for (t in 0 until maxTracks) {
            val occupants = active.filter { it.track == t && nowMs - it.startMs < it.durationMs }
            if (occupants.any { it.fixed }) continue
            var ok = true
            val t1 = minOf(nowMs + scrollDurMs, occupants.map { it.startMs + it.durationMs }.minOrNull() ?: (nowMs + scrollDurMs))
            for (p in occupants) {
                val prevRight0 = scrollLeft(p, nowMs.toFloat(), canvasW) + p.widthPx
                val newLeft0 = scrollLeft(Tracked(item, t, false, startMs, scrollDurMs, widthPx, fontPx), nowMs.toFloat(), canvasW)
                val prevRight1 = scrollLeft(p, t1.toFloat(), canvasW) + p.widthPx
                val newLeft1 = scrollLeft(Tracked(item, t, false, startMs, scrollDurMs, widthPx, fontPx), t1.toFloat(), canvasW)
                val gap = 24f
                if (newLeft0 - prevRight0 < gap || newLeft1 - prevRight1 < gap) {
                    ok = false
                    break
                }
            }
            if (ok) {
                active.add(Tracked(item, t, false, startMs, scrollDurMs, widthPx, fontPx))
                return
            }
        }
    }

    private fun scrollLeft(t: Tracked, atMs: Float, canvasW: Int): Float {
        val elapsed = (atMs - t.startMs).coerceAtLeast(0f)
        val p = (elapsed / t.durationMs).coerceIn(0f, 1f)
        return canvasW - (canvasW + t.widthPx) * p
    }
}
