package dev.pilivr.zipplayer

import java.util.Locale

/** A stable content ID is the only bridge between browsing, history and playback. */
data class Video(
    val id: String,
    val title: String,
    val creator: String = "",
    val poster: String = "",
    val duration: Long = 0,
    val views: Long = 0,
    val cid: Long = 0,
    val part: Int = 1,
    val position: Long = 0,
    val subtitle: String = "",
    val folderId: String = "",
    val folderName: String = "",
    val isLive: Boolean = false,
    val roomId: Long = 0L,
    val aid: Long = 0L
) {
    val local: Boolean get() = id == "demo" || id.startsWith("content://")
    val key: String get() = if (local) id else if (isLive) "live.$roomId" else "web.$id.$cid"
    val label: String get() = if (part > 1) "P$part  ·  $title" else title
}

data class Part(val cid: Long, val index: Int, val label: String, val seconds: Long)
data class Info(val video: Video, val parts: List<Part>, val intro: String = "", val danmaku: Long = 0,
                val published: String = "", val aid: Long = 0, val avatar: String = "")
data class LocalFolder(val id: String, val name: String, val count: Int, val videoIds: List<String> = emptyList())
data class Group(val id: Long, val title: String, val size: Int)
data class Member(val id: Long, val name: String, val avatar: String)
data class Reply(val author: String, val text: String, val likes: Long)
enum class Route(val title: String) {
    HOME("推荐"), POPULAR("热门"), FOLLOW("关注"), LATER("稍后看"), LOCAL("本地片库"),
    SEARCH("搜索"), RESULTS("搜索结果"), DETAIL("视频详情"), PROFILE("我的"), SETTINGS("播放设置"),
    HISTORY("观看历史"), SAVED("我的收藏"), ACCOUNT("扫码登录"), PARTS("分集"), INTRO("简介"),
    RELATED("相关推荐"), COMMENTS("热门评论"), FOLDERS("收藏夹"), FAVORITES("收藏夹"),
    CLOUD_LATER("稍后看"), CLOUD_HISTORY("观看历史"), ABOUT("关于 PiliVR"),
    LIVE("直播"), PARTITION("分区")
}
data class Request(val route: Route, val page: Int = 1, val query: String = "", val cursor: String = "",
                   val refreshIdx: Int = 0)
data class Feed(val videos: List<Video>, val more: Boolean = false, val cursor: String = "",
                val source: String = "")

data class Region(val rid: Int, val name: String)
data class LiveArea(val id: Int, val name: String)
data class LiveDanmuInfo(val token: String, val host: String, val port: Int, val uid: Long,
                         val hosts: List<Pair<String, Int>> = listOf(host to port))

object BiliCatalog {
    val regions = listOf(
        Region(0, "全站"), Region(1, "动画"), Region(3, "音乐"), Region(129, "舞蹈"),
        Region(4, "游戏"), Region(36, "知识"), Region(188, "科技"), Region(234, "运动"),
        Region(223, "汽车"), Region(160, "生活"), Region(211, "美食"), Region(217, "动物圈"),
        Region(119, "鬼畜"), Region(155, "时尚"), Region(5, "娱乐"), Region(181, "影视"),
        Region(177, "纪录片")
    )
    val liveAreas = listOf(
        LiveArea(0, "全部"), LiveArea(2, "网游"), LiveArea(6, "单机"), LiveArea(3, "手游"),
        LiveArea(9, "虚拟主播"), LiveArea(1, "娱乐"), LiveArea(5, "电台"), LiveArea(10, "生活"),
        LiveArea(11, "知识"), LiveArea(13, "赛事")
    )
}

// Ephemeral addresses must never be logged, cached in preferences or exported to previews.
class Tracks(val video: String, val audio: String, val quality: Int, val width: Int, val height: Int,
             val codec: String, val backupVideo: String = "", val backupAudio: String = "",
             val isLive: Boolean = false, val isDash: Boolean = false) {
    fun fallback(): Tracks? = alternate(false)
    // A stalled seek is not a hard failure. Keep the original URLs for
    // the normal, one-shot error fallback if the other CDN cannot open.
    fun retrySeek(): Tracks = if (isDash && !isLive) alternate(true) ?: this else this

    private fun alternate(keepOriginal: Boolean): Tracks? {
        if (backupVideo.isEmpty() && backupAudio.isEmpty()) return null
        return Tracks(backupVideo.ifEmpty { video }, backupAudio.ifEmpty { audio }, quality,
            width, height, codec,
            if (keepOriginal && backupVideo.isNotEmpty()) video else "",
            if (keepOriginal && backupAudio.isNotEmpty()) audio else "",
            isLive = isLive, isDash = isDash)
    }
    fun fallbackAudio(): Tracks? {
        if (!isDash || isLive || audio.isEmpty() || backupAudio.isEmpty()) return null
        return Tracks(video, backupAudio, quality, width, height, codec, backupVideo, isDash = true)
    }
}
class QR(val link: String, val ticket: String, val attempt: Int = 0)
enum class LoginStatus { WAITING, SCANNED, EXPIRED, SUCCESS }
// Diagnostics are deliberately finite. Never pass a server message, a URL or
// an account identifier to the logger.
enum class AuthEvent {
    QR_READY, QR_FAILED, PHONE_SCANNED, EXPIRED, POLL_FAILED,
    NO_HEADERS, DOMAIN_REJECTED, NO_API_SCOPE, PHONE_CONFIRMED,
    VERIFY_RETRY, VERIFY_FAILED, SIGNED_IN, RESTORED, RESTORE_FAILED, MEMORY_ONLY
}
class Problem(val hint: String, val code: Int = 0, val authEvent:AuthEvent?=null) : Exception(hint)

interface Catalogue {
    fun feed(r: Request): Feed
    fun detail(id: String): Info
    fun stream(id: String, cid: Long, quality: Int): Tracks
    fun suggestions(query: String): List<String>
    fun comments(aid: Long, page: Int): List<Reply>
    fun folders(): List<Group>
    fun loginCode(): QR
    fun poll(qr: QR): LoginStatus
    fun cancelLogin() {}
    fun member(): Member?
    fun signOut()
    fun regionFeed(rid: Int, page: Int, ranking: Boolean = false): Feed = feed(Request(Route.POPULAR, page))
    fun popularFeed(mode: Int, page: Int): Feed = feed(Request(Route.POPULAR, page))
    fun liveFeed(areaId: Int, page: Int, following: Boolean = false): Feed = Feed(emptyList())
    fun liveStream(roomId: Long, quality: Int): Tracks = throw Problem("当前环境不支持直播")
    fun liveDanmuInfo(roomId: Long): LiveDanmuInfo? = null
    fun danmakuSegment(cid: Long, segmentIndex: Int): ByteArray = ByteArray(0)
    fun danmakuListXml(cid: Long): ByteArray = ByteArray(0)
    fun reportHistory(aid: Long, cid: Long, progressSec: Long) {}
    fun toggleLike(aid: Long, like: Boolean): Boolean = false
    fun hasLiked(aid: Long): Boolean = false
    fun addCloudLater(bvid: String): Boolean = false
    fun removeCloudLater(aid: Long): Boolean = false
}

fun duration(seconds: Long): String {
    val s = seconds.coerceAtLeast(0)
    return if (s < 3600) "%02d:%02d".format(Locale.ROOT, s / 60, s % 60)
        else "%d:%02d:%02d".format(Locale.ROOT, s / 3600, s / 60 % 60, s % 60)
}

fun count(n: Long): String = when {
    n >= 100000000 -> "%.1f 亿".format(Locale.ROOT, n / 100000000.0)
    n >= 10000 -> "%.1f 万".format(Locale.ROOT, n / 10000.0)
    else -> n.toString()
}

fun qualityName(qn: Int): String = when (qn) {
    0 -> "自动"
    16 -> "360P"
    32 -> "480P"
    64 -> "720P"
    80 -> "1080P"
    112 -> "1080P+"
    116 -> "1080P60"
    120 -> "4K"
    else -> "原画"
}
