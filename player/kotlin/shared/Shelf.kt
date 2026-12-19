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
        if (id != "demo" && !id.startsWith("content://") && !Bili.idPattern.matches(id)) null
        else Video(id,it.str("title"),it.str("by"),Web.poster(it.str("image")),it.num("seconds"),
            it.num("views"),it.num("cid"),it.optInt("part",1),it.num("time"),it.str("sub"))
    }.toMutableList()
    private fun store(key: String, items: List<Video>) {
        val out = JSONArray()
        items.forEach {
            out.put(JSONObject().put("id",it.id).put("title",it.title).put("by",it.creator)
                .put("image",Web.poster(it.poster)).put("seconds",it.duration).put("views",it.views)
                .put("cid",it.cid).put("part",it.part).put("time",it.position).put("sub",it.subtitle))
        }
        prefs.put(key,out.toString())
    }
    val later = restore("later")
    val saved = restore("saved")
    val history = restore("history")
    val terms = array("terms").let { array ->
        List(array.length().coerceAtMost(8)) { array.optString(it) }.filter { it.isNotBlank() }.toMutableList()
    }
    var preference = prefs.get("quality").toIntOrNull()?.takeIf { it in listOf(0,32,64,80) } ?: 0
        set(value) { field=value; prefs.put("quality",value.toString()) }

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
        if (video.id == "demo") return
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
            video.copy(cid=past.cid,part=past.part,position=past.position,duration=past.duration,subtitle=past.subtitle)
    }
}
