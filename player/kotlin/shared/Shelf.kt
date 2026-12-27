package dev.pilivr.zipplayer

import org.json.JSONArray
import org.json.JSONObject

/** App-private, installation-local lists. Account pages are separate and read-only. */
interface Preferences {
    fun get(key: String): String
    fun put(key: String, value: String)
}

class Shelf(private val prefs: Preferences) {
    private fun array(key: String): JSONArray = runCatching { JSONArray(prefs.get(key)) }.getOrElse { JSONArray() }
    private fun restore(key: String): MutableList<Video> = array(key).objects().mapNotNull {
        val id = it.str("id")
        val live = it.optBoolean("live", false) || id.startsWith("live:")
        val roomId = it.num("roomId")
        if (id != "demo" && !id.startsWith("content://") && !Bili.idPattern.matches(id) && !(live && roomId > 0)) null
        else Video(id,it.str("title"),it.str("by"),Web.poster(it.str("image")),it.num("seconds"),
            it.num("views"),it.num("cid"),it.optInt("part",1),it.num("time"),it.str("sub"),
            isLive = live, roomId = roomId, aid = it.num("aid"))
    }.toMutableList()
    private fun store(key: String, items: List<Video>) {
        val out = JSONArray()
        items.forEach {
            out.put(JSONObject().put("id",it.id).put("title",it.title).put("by",it.creator)
                .put("image",Web.poster(it.poster)).put("seconds",it.duration).put("views",it.views)
                .put("cid",it.cid).put("part",it.part).put("time",it.position).put("sub",it.subtitle)
                .put("aid",it.aid).put("live",it.isLive).put("roomId",it.roomId))
        }
        prefs.put(key,out.toString())
    }
    val later = restore("later")
    val saved = restore("saved")
    val history = restore("history")
    val terms = array("terms").let { array ->
        List(array.length().coerceAtMost(8)) { array.optString(it) }.filter { it.isNotBlank() }.toMutableList()
    }
    var preference = prefs.get("quality").toIntOrNull()?.takeIf { it in listOf(0,32,64,80,112,120) } ?: 0
        set(value) { field=value; prefs.put("quality",value.toString()) }

    var edgeMode: EdgeMode = EdgeMode.fromCode(prefs.get("edgeMode").toIntOrNull() ?: 1)
        private set
    var fadeStrength: Float = prefs.get("fadeStrength").toFloatOrNull()?.coerceIn(0.08f, 0.45f) ?: 0.16f
        private set
    var audioOffsetMs: Int = (prefs.get("audioOffsetMs").toIntOrNull() ?: 0).coerceIn(-200, 200)
        private set
    var stereoFormat: Int = (prefs.get("stereoFormat").toIntOrNull() ?: 0).coerceIn(0, 4)
        private set

    fun setEdgeMode(mode: EdgeMode) { edgeMode = mode; prefs.put("edgeMode", mode.code.toString()) }
    fun setFadeStrength(value: Float) {
        fadeStrength = value.coerceIn(0.08f, 0.45f)
        prefs.put("fadeStrength", fadeStrength.toString())
    }
    fun setAudioOffsetMs(ms: Int) {
        audioOffsetMs = ms.coerceIn(-200, 200)
        prefs.put("audioOffsetMs", audioOffsetMs.toString())
    }
    fun setStereoFormat(format: Int) {
        stereoFormat = format.coerceIn(0, 4)
        prefs.put("stereoFormat", stereoFormat.toString())
    }

    var playbackRate: Float = prefs.get("playbackRate").toFloatOrNull()?.takeIf { it in PLAYBACK_RATES } ?: 1.0f
        private set
    var autoNext: Boolean = prefs.get("autoNext") != "false"
        private set
    var nightMode: Boolean = prefs.get("nightMode") == "true"
        private set
    var passthroughMode: Boolean = prefs.get("passthroughMode") == "true"
        private set
    var danmakuEnabled: Boolean = prefs.get("danmakuEnabled") != "false"
        private set
    var danmakuArea: Float = prefs.get("danmakuArea").toFloatOrNull()?.takeIf { it in DANMAKU_AREAS } ?: 0.50f
        private set
    var danmakuFontScale: Float = prefs.get("danmakuFontScale").toFloatOrNull()?.takeIf { it in DANMAKU_FONT_SCALES } ?: 1.0f
        private set
    var danmakuAlpha: Float = prefs.get("danmakuAlpha").toFloatOrNull()?.takeIf { it in DANMAKU_ALPHAS } ?: 0.85f
        private set
    var danmakuSpeed: Float = prefs.get("danmakuSpeed").toFloatOrNull()?.takeIf { it in DANMAKU_SPEEDS } ?: 1.0f
        private set

    fun setPlaybackRate(value: Float) {
        if (value !in PLAYBACK_RATES) return
        playbackRate = value; prefs.put("playbackRate", value.toString())
    }
    fun setAutoNext(value: Boolean) {
        autoNext = value; prefs.put("autoNext", value.toString())
    }
    fun setNightMode(value: Boolean) {
        nightMode = value
        prefs.put("nightMode", value.toString())
    }
    fun setPassthroughMode(value: Boolean) {
        passthroughMode = value; prefs.put("passthroughMode", value.toString())
    }
    fun setDanmakuEnabled(value: Boolean) {
        danmakuEnabled = value; prefs.put("danmakuEnabled", value.toString())
    }
    fun setDanmakuArea(value: Float) {
        if (value !in DANMAKU_AREAS) return
        danmakuArea = value; prefs.put("danmakuArea", value.toString())
    }
    fun setDanmakuFontScale(value: Float) {
        if (value !in DANMAKU_FONT_SCALES) return
        danmakuFontScale = value; prefs.put("danmakuFontScale", value.toString())
    }
    fun setDanmakuAlpha(value: Float) {
        if (value !in DANMAKU_ALPHAS) return
        danmakuAlpha = value; prefs.put("danmakuAlpha", value.toString())
    }
    fun setDanmakuSpeed(value: Float) {
        if (value !in DANMAKU_SPEEDS) return
        danmakuSpeed = value; prefs.put("danmakuSpeed", value.toString())
    }

    companion object {
        private val PLAYBACK_RATES = listOf(0.5f, 0.75f, 1.0f, 1.25f, 1.5f, 2.0f)
        private val DANMAKU_AREAS = listOf(0.25f, 0.50f, 0.75f, 1.0f)
        private val DANMAKU_FONT_SCALES = listOf(0.75f, 1.0f, 1.25f)
        private val DANMAKU_ALPHAS = listOf(0.50f, 0.70f, 0.85f, 1.0f)
        private val DANMAKU_SPEEDS = listOf(0.75f, 1.0f, 1.25f)
    }

    fun toggle(video: Video, bookmark: Boolean): Boolean {
        val list = if (bookmark) saved else later
        val added = !list.removeAll { it.id == video.id }
        if (added) list.add(0,video)
        if (list.size > 160) list.removeAt(list.lastIndex)
        store(if (bookmark) "saved" else "later",list)
        return added
    }
    fun remember(term: String) {
        terms.remove(term)
        if (term.isNotBlank()) terms.add(0,term.take(96))
        while (terms.size > 8) terms.removeAt(terms.lastIndex)
        prefs.put("terms",JSONArray(terms).toString())
    }
    fun clearTerms() { terms.clear(); prefs.put("terms","[]") }
    fun clearHistory() { history.clear(); prefs.put("history","[]") }
    fun record(video: Video, elapsedMs: Long, lengthMs: Long, finished: Boolean) {
        if (video.id == "demo" || video.isLive) return
        val total = if (lengthMs > 0) lengthMs / 1000 else video.duration
        val at = if (finished || (total > 0 && elapsedMs / 1000 >= total - 3)) 0 else (elapsedMs / 1000).coerceAtLeast(0)
        val item = video.copy(duration=total,position=at)
        if (history.firstOrNull() == item) return
        history.removeAll { it.id == video.id }
        history.add(0,item)
        if (history.size > 80) history.removeAt(history.lastIndex)
        store("history",history)
    }
    fun progress(video: Video): Video {
        val past = history.firstOrNull { it.id == video.id } ?: return video
        return if (video.cid != 0L && past.cid != video.cid && video.part > 1) video else
            video.copy(aid=if (video.aid > 0) video.aid else past.aid,
                cid=if (past.cid > 0) past.cid else video.cid,part=past.part,position=past.position,
                duration=if (past.duration > 0) past.duration else video.duration,
                subtitle=if (past.subtitle.isNotEmpty()) past.subtitle else video.subtitle)
    }
}
