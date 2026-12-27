package dev.pilivr.zipplayer

import dev.pilivr.zipplayer.Route.*
import java.util.Locale
import kotlin.math.abs
import kotlin.math.min
import kotlin.math.roundToInt

/** The 4:3 selection window in the PiliVR-B light frosted-glass language. */
class Pages(private val ui: Portal, private val c: Surface2D) {
    private val p = ui.page
    private val o = ui.host.options()
    private val m = ui.member
    private val laterIds = ui.shelf.later.mapTo(HashSet()) { it.id }
    private val hits = mutableListOf<Hit>()
    private val frame = Box(3, 3, 1530, 1338)
    private val full = Box(0, 0, 1536, 1344)
    private val root = p.route in Portal.tabs
    private val ink = 0xff202126.toInt()
    private val inkStrong = 0xff15161a.toInt()
    private val sub = 0xff55565a.toInt()
    private val muted = 0xff626368.toInt()
    private val accent = 0xff175c94.toInt()
    private val teal = 0xff9ed9e2.toInt()
    private val levels = listOf("2D 原画", "轻微", "标准", "增强")
    private var moving = false
    private var moveOffset = 0

    private val gridLeft = 40
    private val cardW = 346
    private val cardH = 292
    private val homeGridTop = 358

    private var clipTop = p.top
    private fun beginList(top: Int = p.top) {
        moveOffset = maxOf(0, p.scrollY)
        moving = true
        clipTop = top
        c.beginList(top, p.bottom, moveOffset)
    }
    private fun endList(n: Int) {
        if (!moving) return
        c.endList()
        moving = false
        val max = p.limit(n)
        if (max > 0) {
            val length = p.bottom - clipTop - 20
            val bar = (length * length / (length + max)).coerceIn(42, length)
            val y = clipTop + 10 + ((length - bar) * p.scrollY.coerceAtLeast(0).toDouble() / max).toInt()
            c.fill(Box(1504, y, 5, bar), 3, 0x38272832)
        }
    }
    private inline fun <T> rows(all: List<T>, top: Int, draw: (Int, T) -> Unit) {
        if (p.scrollY < 0) {
            p.visible(all).forEachIndexed(draw)
            return
        }
        val sy = maxOf(0, p.scrollY)
        val first = (((sy + p.top - top) / p.pitch).coerceAtLeast(0)) * p.columns
        val end = minOf(all.size, (((sy + p.bottom - top) / p.pitch) + 1) * p.columns)
        for (i in first until end) draw(i, all[i])
    }
    private fun preloadVideos(all: List<Video>, top: Int) {
        if (all.isEmpty()) return
        val first: Int
        val end: Int
        if (p.scrollY < 0) {
            first = p.offset
            end = minOf(all.size, p.offset + p.step)
        } else {
            val sy = maxOf(0, p.scrollY)
            first = (((sy + p.top - top) / p.pitch).coerceAtLeast(0)) * p.columns
            end = minOf(all.size, (((sy + p.bottom - top) / p.pitch) + 1) * p.columns)
        }
        val aheadEnd = minOf(all.size, end + p.columns * 3)
        for (i in end until aheadEnd) {
            val v = all[i]
            val ref = if (v.local) v.id else v.poster
            if (ref.isNotEmpty()) c.preload(ref)
        }
        val aboveStart = maxOf(0, first - p.columns)
        for (i in aboveStart until first) {
            val v = all[i]
            val ref = if (v.local) v.id else v.poster
            if (ref.isNotEmpty()) c.preload(ref)
        }
    }
    private fun hit(key: String, b: Box, primary: Boolean = false, press: () -> Unit) {
        if (moving) {
            val y = maxOf(clipTop, b.y - moveOffset)
            val h = minOf(p.bottom, b.b - moveOffset) - y
            if (h >= 48) hits.add(Hit(key, b.copy(y = y, h = h), primary, press))
        } else hits.add(Hit(key, b, primary, press))
    }
    private fun cut(s: String, width: Int, size: Int, bold: Boolean = false): String {
        if (s.isEmpty() || c.measure(s, size, bold) <= width) return s
        var low = 0
        var high = s.length
        while (low < high) {
            val mid = (low + high + 1) / 2
            if (c.measure(s.take(mid) + "…", size, bold) <= width) low = mid else high = mid - 1
        }
        if (low > 0 && s[low - 1].isHighSurrogate()) low--
        return s.take(low) + "…"
    }
    private fun line(s: String, x: Int, y: Int, size: Int, width: Int, color: Int = ink, bold: Boolean = false) {
        if (s.isNotEmpty()) c.text(cut(s, width, size, bold), x.toFloat(), y.toFloat(), size, color, bold)
    }
    private fun center(s: String, x: Int, y: Int, size: Int, width: Int, color: Int = ink, bold: Boolean = false) {
        val text = cut(s, width, size, bold)
        c.text(text, x - c.measure(text, size, bold) * .5f, y.toFloat(), size, color, bold)
    }
    private fun lines(raw: String, size: Int, width: Int, bold: Boolean = false, n: Int = 1000): List<String> {
        var s = raw.trim()
        val out = mutableListOf<String>()
        while (s.isNotEmpty() && out.size < n) {
            val part = s.take(120)
            if (c.measure(part, size, bold) <= width && part.length == s.length) { out.add(part); break }
            val t = cut(part, width, size, bold).removeSuffix("…")
            var len = t.length.coerceAtLeast(1)
            if (len < s.length && s[len].isLowSurrogate()) len++
            val space = s.take(len).lastIndexOf(' ')
            if (space > len * .7) len = space + 1
            out.add(if (out.size == n - 1 && len < s.length) cut(s, width, size, bold) else s.take(len).trimEnd())
            s = s.drop(len).trimStart()
        }
        return out
    }
    private fun glass(b: Box, r: Int = 26, on: Boolean = false) {
        if (on) {
            c.fill(b.copy(y = b.y + 3), r, 0x14242323)
            c.gradient(b, r, 0xffffffff.toInt(), 0xfff6f8fa.toInt())
            c.edge(b, r, 0xffffffff.toInt(), 1.4f)
        } else {
            c.fill(b, r, 0x69ffffff)
            c.edge(b, r, 0x8cffffff.toInt(), 1.2f)
        }
    }
    private fun button(key: String, b: Box, label: String, icon: Icon? = null, on: Boolean = false,
                       primary: Boolean = false, size: Int = 24, filled: Boolean = false,
                       press: () -> Unit) {
        val dark = filled
        when {
            dark -> {
                c.fill(b, b.h / 2, 0xff242326.toInt())
                c.edge(b, b.h / 2, 0x22ffffff, 1f)
            }
            on -> {
                c.fill(b.copy(y = b.y + 2), b.h / 2, 0x1a242321)
                c.fill(b, b.h / 2, 0xffffffff.toInt())
                c.edge(b, b.h / 2, 0x665ab6c4, 1.3f)
            }
            else -> {
                c.fill(b, b.h / 2, 0x6effffff)
                c.edge(b, b.h / 2, 0x70ffffff, 1f)
            }
        }
        val fg = if (dark) 0xffffffff.toInt() else if (on) inkStrong else ink
        val sym = min(size + 4, b.h - 20)
        val gap = if (icon != null && label.isNotEmpty()) sym + 10 else 0
        val str = cut(label, b.w - 22 - gap, size, dark || on)
        val left = b.cx - ((c.measure(str, size, dark || on) + gap) / 2).roundToInt()
        if (icon != null) c.icon(icon, if (label.isEmpty()) b.cx else left + sym / 2, b.cy, sym, fg)
        if (str.isNotEmpty()) c.text(str, (left + gap).toFloat(), b.cy + size * .35f, size, fg, dark || on)
        hit(key, b, primary, press)
    }
    private fun circle(key: String, x: Int, y: Int, icon: Icon, selected: Boolean = false,
                       diameter: Int = 56, press: () -> Unit) {
        button(key, Box(x, y, diameter, diameter), "", icon, selected, size = 26, press = press)
    }
    private fun capsuleAction(key: String, b: Box, label: String, icon: Icon? = null, press: () -> Unit) {
        c.fill(b.copy(y = b.y + 3), 27, 0x1a17425c)
        c.gradient(b, 27, 0xfff8fcfe.toInt(), 0xffe0f0f5.toInt())
        c.edge(b, 27, 0x995aa4b8.toInt(), 1.6f)
        c.gradient(Box(b.x + 24, b.y + 1, b.w - 48, 2), 1, 0x00ffffff, 0xe6ffffff.toInt(), true)
        val fg = 0xff15547a.toInt()
        val sym = if (icon != null) 24 else 0
        val gap = if (icon != null) 8 else 0
        val str = cut(label, b.w - 28 - sym - gap, 22, true)
        val left = b.cx - ((c.measure(str, 22, true) + sym + gap) / 2).roundToInt()
        if (icon != null) c.icon(icon, left + sym / 2, b.cy, sym, fg)
        c.text(str, (left + sym + gap).toFloat(), b.cy + 22 * .35f, 22, fg, true)
        hit(key, b, press = press)
    }
    private fun tinyBadge(s: String, x: Int, y: Int, inkColor: Int = 0xffffffff.toInt()) {
        val width = (c.measure(s, 20, true) + 24).roundToInt()
        c.fill(Box(x, y, width, 34), 12, 0xd9101115.toInt())
        center(s, x + width / 2, y + 24, 20, width - 8, inkColor, true)
    }
    private fun emblem(x: Int, y: Int) {
        c.fill(Box(x, y - 20, 40, 40), 12, 0xff202126.toInt())
        c.icon(Icon.PLAY, x + 22, y, 22, 0xffffffff.toInt())
        c.text("PiliVR", (x + 52).toFloat(), (y + 11).toFloat(), 32, inkStrong, true)
    }
    private fun avatar(ref: String, b: Box) {
        c.fill(b, b.h, 0x40ffffff)
        if (ref.isBlank() || !c.photo(ref, b, b.h)) c.icon(Icon.ACCOUNT, b.cx, b.cy, (b.h * .54f).toInt(), sub)
        c.edge(b, b.h, 0xffffffff.toInt(), 1.6f)
    }
    private fun cover(v: Video, b: Box, r: Int = 20) {
        val ref = if (v.local) v.id else v.poster
        if (ref.isNotEmpty() && c.photo(ref, b, r)) return
        val shade = when ((v.id.hashCode() and Int.MAX_VALUE) % 4) {
            0 -> 0xff3c6c80.toInt()
            1 -> 0xff5d5a88.toInt()
            2 -> 0xff3b716d.toInt()
            else -> 0xff55587d.toInt()
        }
        c.gradient(b, r, shade, 0xff263545.toInt(), true)
        val d = min(b.h / 2, b.w / 3)
        c.fill(Box(b.cx - d / 2, b.cy - d / 2, d, d), d, 0x1fffffff)
        c.icon(if (v.id == "demo") Icon.PLAY else Icon.SCREEN, b.cx, b.cy, (d * .48).toInt(), 0xd9ffffff.toInt())
    }
    private fun header() {
        if (!root) {
            circle("back", 34, 25, Icon.BACK) { ui.back() }
            emblem(104, 53)
            hit("brand", Box(98, 24, 156, 58)) { ui.go(HOME) }
        } else {
            emblem(40, 53)
            hit("brand", Box(36, 24, 218, 58)) { ui.go(HOME) }
        }
        val track = Box(262, 22, 832, 62)
        c.fill(track, 31, 0xbadfe2e5.toInt())
        c.edge(track, 31, 0x90ffffff.toInt(), 1f)
        val entries = listOf("推荐", "直播", "分区", "热门", "关注", "稍后看", "本地")
        val keys = listOf("tab:HOME", "tab:LIVE", "tab:PARTITION", "tab:POPULAR", "tab:FOLLOW", "tab:LATER", "local")
        val routes = listOf(HOME, LIVE, PARTITION, POPULAR, FOLLOW, LATER, LOCAL)
        entries.forEachIndexed { i, label ->
            val key = keys[i]
            val route = routes[i]
            val b = Box(268 + i * 118, 27, 112, 52)
            val selected = when (key) {
                "tab:HOME" -> p.route == HOME && p.query.isEmpty()
                "tab:LATER" -> p.route == LATER || p.route == CLOUD_LATER
                else -> p.route == route
            }
            if (selected) {
                c.fill(b.copy(y = b.y + 2), 26, 0x18242323)
                c.fill(b, 26, 0xffffffff.toInt())
            }
            center(label, b.cx, b.cy + 8, 24, b.w - 10, if (selected) inkStrong else sub, selected)
            hit(key, b) { ui.go(route) }
        }
        button("search", Box(1102, 23, 98, 60), "搜索", Icon.SEARCH, p.route in listOf(SEARCH, RESULTS), size = 22) {
            if (p.route == RESULTS) ui.editSearch() else ui.go(SEARCH)
        }
        val ptOn = ui.shelf.passthroughMode
        button("passthrough", Box(1208, 23, 76, 60), if (ptOn) "通透" else "沉浸", on = ptOn, size = 21) {
            ui.togglePassthroughMode()
        }
        circle("dual", 1292, 24, Icon.SPLIT, ui.theater.active, diameter = 56) { openDefaultTheater() }
        circle("settings", 1356, 24, Icon.SLIDERS, p.route == SETTINGS, diameter = 56) { ui.go(SETTINGS) }
        val av = Box(1422, 22, 62, 62)
        avatar(m?.avatar.orEmpty(), av)
        if (p.route == PROFILE) c.edge(av, 31, accent, 2.6f)
        hit("profile", av) { ui.go(PROFILE) }
    }
    private fun openDefaultTheater() {
        val item = ui.hero(p) ?: p.list.firstOrNull() ?: ui.shelf.history.firstOrNull()
            ?: ui.host.files().firstOrNull() ?: Video("demo", "1080P 测试片", "PiliVR", duration = 12)
        ui.openTheater(item, ui.entries(p).ifEmpty { p.list }, stereo = true)
    }
    private fun pager(y: Int, total: Int = ui.total(p), step: Int = p.step,
                      prev: () -> Unit = { ui.more(-1) }, next: () -> Unit = { ui.more(1) },
                      prevX: Int = 1264, nextX: Int = 1432) {
        if (p.scrollY >= 0) {
            if (p.scrollY > 0) circle("prev", prevX, y, Icon.UP, diameter = 54) { ui.scroll(-p.pitch) }
            if (p.scrollY < p.limit(total) || p.hasNext) circle("next", nextX, y, Icon.DOWN, diameter = 54) { ui.scroll(p.pitch) }
            return
        }
        val more = p.hasNext || (if (p.route == INTRO) (p.number + 1) * step else p.end) < total
        val before = p.number > 0
        if (before) circle("prev", prevX, y, Icon.BACK, diameter = 54, press = prev)
        if (more && !p.waiting) circle("next", nextX, y, Icon.NEXT, diameter = 54, press = next)
        val info = when {
            p.waiting -> "加载中"
            p.hasNext -> "第 ${p.number + 1} 页"
            total > step -> "${p.number + 1} / ${maxOf(p.offsets.size, (total + step - 1) / step)}"
            else -> ""
        }
        center(info, (prevX + nextX + 54) / 2, y + 35, 21, 120, muted)
    }
    private fun progress(v: Video, b: Box) {
        if (v.position <= 0 || v.duration <= 0) return
        c.fill(b, b.h, 0x4f645750)
        c.fill(b.copy(w = (b.w * v.position.toDouble() / v.duration).roundToInt().coerceIn(4, b.w)), b.h, accent)
    }
    private fun card(v0: Video, index: Int, b: Box, primary: Boolean = false) {
        val v = if (p.route in listOf(HISTORY, CLOUD_HISTORY)) v0 else ui.shelf.progress(v0)
        val key = "card:$index:${v.id}"
        val focused = p.focus == key
        if (focused) {
            val shelf = Box(b.x - 8, b.y - 8, b.w + 16, b.h + 16)
            c.fill(shelf.copy(y = shelf.y + 8), 28, 0x1a425b6d)
            c.gradient(shelf, 26, 0x8cffffff.toInt(), 0x6bffffff)
            c.edge(shelf, 26, 0xc8ffffff.toInt(), 2f)
            c.fill(Box(b.x + 22, b.b - 8, b.w - 44, 4), 2, teal)
        }
        val im = Box(b.x, b.y, b.w, 174)
        cover(v, im, 19)
        c.edge(im, 19, 0x1a000000, 1f)
        if (v.duration > 0) {
            val time = duration(v.duration)
            val w = (c.measure(time, 20, true) + 24).roundToInt()
            c.fill(Box(im.r - w - 10, im.b - 44, w, 34), 12, 0xeb101115.toInt())
            center(time, im.r - 10 - w / 2, im.b - 20, 20, w - 8, 0xffffffff.toInt(), true)
        }
        if (v.position > 0) {
            progress(v, Box(im.x + 12, im.b - 7, im.w - 24, 4))
        }
        val laterSaved = v.id in laterIds
        val saveBox = Box(b.x + 10, b.y + 10, 48, 48)
        c.fill(saveBox, 24, if (laterSaved) 0xe6175c94.toInt() else 0xbf11151a.toInt())
        c.icon(Icon.SAVED, saveBox.cx, saveBox.cy, 24, 0xffffffff.toInt())
        hit("save:$index", saveBox) { ui.mark(v, false) }

        val titleColor = if (focused) accent else ink
        lines(v.label, 23, b.w - 8, true, 2).forEachIndexed { i, s ->
            line(s, b.x + 4, b.y + 207 + i * 31, 23, b.w - 8, titleColor, true)
        }
        val viewsText = if (v.views > 0) "  ·  " + count(v.views) + " 播放" else ""
        val by = if (v.creator.isNotEmpty()) v.creator else if (v.local) "本地片库" else "哔哩哔哩"
        line(by + viewsText, b.x + 4, b.y + 273, 20, b.w - 8, if (focused) 0xff5d7485.toInt() else muted)
        hit(key, b, primary) { ui.detail(v) }
    }
    private fun home() {
        beginList()
        if (p.scrollY <= 290) {
            val v = ui.hero(p)
            val hero = Box(40, 104, 1456, 168)
            c.gradient(hero, 28, 0xffe8e2de.toInt(), 0xffd4c7c0.toInt(), true)
            if (v != null) {
                cover(v, hero, 28)
                c.gradient(Box(40, 104, 980, 168), 28, 0xffeee9e5.toInt(), 0x00eee9e5, true)
                c.gradient(Box(40, 104, 620, 168), 28, 0xffeee9e5.toInt(), 0x00eee9e5, true)
                c.edge(hero, 28, 0x99ffffff.toInt(), 1.4f)
                val eyebrow = (if (v.position > 0) "继续观看" else "为你精选") + "   ·   " + v.creator.ifEmpty { if (v.local) "本地片库" else "哔哩哔哩" }
                line(eyebrow, 76, 146, 19, 640, 0xff4e4948.toInt())
                line(v.label, 76, 192, 35, 860, 0xff262122.toInt(), true)
                if (v.duration > 0) {
                    c.fill(Box(76, 218, 193, 6), 3, 0x2e473a35)
                    val ratio = (v.position.toDouble() / v.duration).coerceIn(0.0, 1.0)
                    val w = (193 * ratio).roundToInt()
                    if (w > 0) c.fill(Box(76, 218, w.coerceAtLeast(6), 6), 3, 0xff645750.toInt())
                    val ts = if (v.position > 0) duration(v.position) + " / " + duration(v.duration) else duration(v.duration)
                    line(ts, 284, 228, 19, 260, 0xff4e4948.toInt())
                }
                val label = if (v.position > 0) "3D 续播" else "3D 播放"
                button("hero:play", Box(1164, 158, 204, 64), label, Icon.PLAY, primary = true, size = 25, filled = true) { ui.play(v) }
                val savedLater = v.id in laterIds
                val laterB = Box(1392, 158, 64, 64)
                c.fill(laterB, 32, if (savedLater) 0xffd8ecef.toInt() else 0xb8ffffff.toInt())
                c.icon(Icon.SAVED, laterB.cx, laterB.cy, 28, if (savedLater) accent else ink)
                hit("hero:later", laterB) { ui.mark(v, false) }
            } else {
                center(if (p.waiting) "正在准备推荐…" else "从本地视频开始", 620, 188, 30, 800, ink, true)
                button("browse", Box(76, 210, 230, 52), "本地片库", Icon.LOCAL, size = 22, filled = true) { ui.go(LOCAL) }
            }
        }

        val activeName = p.query.ifEmpty { "为你推荐" }
        line(activeName, 44, 328, 28, 320, inkStrong, true)
        if (o.current.isNotBlank()) {
            button("return", Box(232, 290, 176, 54), "返回播放", Icon.PLAY, size = 21) { ui.host.act(Action.RESUME) }
        }
        if (p.error.isNotEmpty() && ui.total(p) > 0) {
            capsuleAction("retry", Box(1300, 290, 196, 54), "重试加载", Icon.RELOAD) { ui.retry() }
        } else if (p.query.isNotEmpty()) {
            capsuleAction("resetTopic", Box(1312, 290, 184, 54), "回到推荐") { ui.topic("") }
        } else {
            capsuleAction("refresh", Box(1320, 290, 176, 54), "换一批", Icon.RELOAD) { ui.refresh() }
        }

        val cards = ui.entries(p)
        if (cards.isEmpty() && !p.waiting) {
            center(p.error.ifBlank { "暂时没有推荐" }, 768, 520, 30, 1200, ink, true)
            if (p.error.isNotEmpty()) button("retry", Box(638, 556, 260, 64), "重新加载", Icon.RELOAD, size = 24, filled = true) { ui.refresh() }
        } else if (cards.isEmpty()) {
            placeholders(homeGridTop, 2)
        }
        rows(cards, homeGridTop) { i, it ->
            card(it, i, Box(gridLeft + (i % 4) * 368, homeGridTop + (i / 4) * p.pitch, cardW, cardH), false)
        }
        preloadVideos(cards, homeGridTop)
        endList(cards.size)
    }
    private fun placeholders(y: Int, n: Int) {
        for (i in 0 until n * 4) {
            val x = gridLeft + i % 4 * 368
            val top = y + i / 4 * p.pitch
            c.gradient(Box(x, top, cardW, 174), 19, 0x30b8c9d6, 0x18c6d6e4, true)
            c.fill(Box(x + 4, top + 194, 260, 20), 10, 0x24ffffff)
            c.fill(Box(x + 4, top + 234, 178, 16), 8, 0x1cffffff)
        }
    }

    private fun empty(icon: Icon, title: String, detail: String, action: String, key: String = "empty", onClick: () -> Unit) {
        c.fill(Box(687, 469, 162, 162), 81, 0x69ffffff)
        c.icon(icon, 768, 550, 76, accent)
        center(title, 768, 705, 38, 1390, ink, true)
        center(detail, 768, 760, 26, 1320, sub)
        button(key, Box(624, 815, 288, 74), action, primary = true, filled = true, size = 27, press = onClick)
    }
    private fun accountRequired() {
        val by = when (p.route) {
            FOLLOW -> "关注的 UP 主更新"
            FOLDERS, FAVORITES -> "B 站收藏夹"
            CLOUD_HISTORY -> "B 站观看历史"
            else -> "B 站稍后看"
        }
        empty(Icon.ACCOUNT, "登录后查看$by", "游客也可以搜索视频，使用本机历史和片单。", "扫码登录", "signIn") { ui.signIn() }
    }
    private fun grid() {
        val online = p.route in setOf(CLOUD_HISTORY, CLOUD_LATER, FOLDERS, FAVORITES)
        when (p.route) {
            RESULTS -> {
                val field = Box(46, 127, 938, 64)
                glass(field, 32, true)
                c.icon(Icon.SEARCH, 84, 159, 30, sub)
                line(p.query, 119, 170, 28, 823, ink, true)
                hit("edit", field) { ui.editSearch() }
            }
            LATER, CLOUD_LATER, HISTORY, CLOUD_HISTORY, SAVED, FOLDERS -> {
                val local = when (p.route) {
                    HISTORY, CLOUD_HISTORY -> HISTORY
                    LATER, CLOUD_LATER -> LATER
                    else -> SAVED
                }
                val remote = when (local) { HISTORY -> CLOUD_HISTORY; LATER -> CLOUD_LATER; else -> FOLDERS }
                line(local.title, 49, 174, 32, 238, ink, true)
                button("device", Box(296, 131, 152, 58), "本机", on = !online, size = 24) {
                    if (online) ui.back()
                }
                button("cloud", Box(466, 131, 152, 58), "B 站", on = online, size = 24) {
                    if (!online) ui.go(remote)
                }
                if (!online && p.route == HISTORY && p.list.isNotEmpty())
                    button("clear", Box(944, 131, 232, 58), "清除本机历史", size = 23) { ui.confirm("history") }
            }
            else -> {
                val name = when (p.route) {
                    POPULAR -> "全站热门"
                    FOLLOW -> "关注更新"
                    RELATED -> "相关推荐"
                    FAVORITES -> p.title
                    else -> p.route.title
                }
                line(name, 49, 174, 33, 940, ink, true)
            }
        }
        if (p.route in Portal.accountPages && m == null) { accountRequired(); return }
        if (p.error.isNotEmpty() && ui.total(p) > 0) {
            button("retry", Box(1051, 131, 185, 58), "重试", Icon.RELOAD, size = 23, on = true) { ui.retry() }
        } else if (p.route in listOf(POPULAR, FOLLOW, RELATED) && !p.waiting) {
            button("refresh", Box(1051, 131, 175, 58), "刷新", Icon.RELOAD, size = 23) { ui.refresh() }
        }
        pager(133)
        feedContent()
    }

    private fun feedContent() {
        val total = ui.total(p)
        when {
            p.waiting && total == 0 -> placeholders(p.top + 10, 2)
            p.error.isNotEmpty() && total == 0 -> errorView()
            total == 0 -> {
                val hint = when (p.route) {
                    RESULTS -> "没有找到相关视频"
                    HISTORY -> "还没有观看记录"
                    SAVED -> "还没有收藏视频"
                    LATER -> "还没有加入稍后看的视频"
                    else -> "这里暂时没有内容"
                }
                val help = when (p.route) {
                    HISTORY -> "开始播放后，可以在这里找回上次的进度。"
                    SAVED -> "在详情页点收藏，视频会保存在本机片单。"
                    LATER -> "点首页书签或详情页「稍后看」，把想看的视频留到下次。"
                    RESULTS -> "换个关键词，或输入完整的 BV 号。"
                    else -> "稍后再来，或先看其他视频。"
                }
                val find = p.route == RESULTS
                empty(if (find) Icon.SEARCH else Icon.SAVED, hint, help, if (find) "重新搜索" else "浏览推荐") {
                    if (find) ui.editSearch() else ui.go(HOME)
                }
            }
            p.route == FOLDERS -> {
                beginList()
                rows(p.folders, p.top) { i, it ->
                    val b = Box(40 + (i % 2) * 734, p.top + (i / 2) * p.pitch, 708, 128)
                    glass(b)
                    c.icon(Icon.LOCAL, b.x + 63, b.cy, 48, accent)
                    line(it.title, b.x + 120, b.cy - 2, 28, 500, ink, true)
                    line("${it.size} 个视频", b.x + 120, b.cy + 37, 22, 436, sub)
                    c.icon(Icon.NEXT, b.r - 45, b.cy, 28, sub)
                    hit("folder:${it.id}", b, i == 0) { ui.folder(it) }
                }
                endList(p.folders.size)
            }
            else -> {
                beginList()
                rows(p.list, p.top) { i, it ->
                    card(it, i, Box(gridLeft + (i % 4) * 368, p.top + (i / 4) * p.pitch, cardW, cardH), i == 0)
                }
                preloadVideos(p.list, p.top)
                endList(p.list.size)
            }
        }
    }

    private fun partition() {
        line("B 站分区", 48, 157, 32, 230, ink, true)
        button("regionMode:dynamic", Box(288, 114, 150, 50), "分区动态", on = !p.regionRanking, size = 22) { ui.setRegionRanking(false) }
        button("regionMode:ranking", Box(450, 114, 150, 50), "分区排行", on = p.regionRanking, size = 22) { ui.setRegionRanking(true) }
        capsuleAction("regionRefresh", Box(1304, 114, 192, 50), if (p.regionRanking) "刷新" else "换一批", Icon.RELOAD) { ui.refresh() }
        BiliCatalog.regions.forEachIndexed { i, region ->
            val b = if (i < 9) Box(40 + i * 162, 178, 154, 48)
                else Box(40 + (i - 9) * 162, 236, 154, 48)
            button("region:${region.rid}", b, region.name, on = p.regionId == region.rid, size = 21) { ui.setRegion(region.rid) }
        }
        feedContent()
    }

    private fun live() {
        line("B 站直播", 48, 157, 32, 230, ink, true)
        button("liveTab:0", Box(288, 114, 152, 50), "推荐直播", on = p.liveTab == 0, size = 22) { ui.setLiveTab(0) }
        button("liveTab:1", Box(452, 114, 152, 50), "关注开播", on = p.liveTab == 1, size = 22) { ui.setLiveTab(1) }
        capsuleAction("liveRefresh", Box(1304, 114, 192, 50), "刷新", Icon.RELOAD) { ui.refresh() }
        if (p.liveTab == 0) {
            BiliCatalog.liveAreas.forEachIndexed { i, area ->
                button("liveArea:${area.id}", Box(40 + i * 146, 180, 134, 48), area.name,
                    on = p.liveAreaId == area.id, size = 20) { ui.setLiveArea(area.id) }
            }
        }
        if (p.liveTab == 1 && ui.member == null) {
            glass(Box(368, 390, 800, 540), 32)
            center("登录 B 站查看关注主播开播", 768, 575, 34, 740, ink, true)
            center("登录后即可同步关注主播的实时开播动态", 768, 636, 25, 740, sub)
            button("liveSignIn", Box(624, 706, 288, 72), "去登录", Icon.ACCOUNT, primary = true, size = 26, filled = true) { ui.signIn() }
            return
        }
        val list = p.list
        when {
            p.waiting && list.isEmpty() -> placeholders(p.top + 10, 2)
            p.error.isNotEmpty() && list.isEmpty() -> errorView()
            list.isEmpty() -> {
                if (p.liveTab == 0) empty(Icon.SCREEN, "暂时没有直播推荐", "换个分区或稍后刷新试试。", "刷新", "liveEmptyRefresh") { ui.refresh() }
                else empty(Icon.SCREEN, "关注的主播暂未开播", "稍后再来看看，或去推荐直播看看其他主播。", "推荐直播", "liveToRecommend") { ui.setLiveTab(0) }
            }
            else -> {
                beginList()
                rows(list, p.top) { i, item ->
                    liveCard(item, i, Box(gridLeft + (i % 4) * 368, p.top + (i / 4) * p.pitch, cardW, cardH), i == 0, list)
                }
                preloadVideos(list, p.top)
                endList(list.size)
            }
        }
    }

    private fun liveCard(v: Video, index: Int, b: Box, primary: Boolean, queue: List<Video>) {
        val key = "card:$index:${v.id}"
        val focused = p.focus == key
        if (focused) {
            c.edge(b.inset(-6), 26, 0x99246bd6.toInt(), 2.4f)
        }
        val im = Box(b.x, b.y, b.w, 174)
        cover(v, im, 19)
        c.edge(im, 19, 0x1a000000, 1f)
        val badge = Box(im.x + 10, im.y + 10, 92, 34)
        c.fill(badge, 12, 0xe8e84545.toInt())
        center("直播中", badge.cx, badge.y + 24, 19, badge.w - 10, 0xffffffff.toInt(), true)
        val hot = if (v.views >= 10000) String.format(Locale.ROOT, "人气 %.1f万", v.views / 10000.0) else "人气 ${v.views}"
        val hw = (c.measure(hot, 18, true) + 24).roundToInt().coerceIn(80, b.w - 20)
        c.fill(Box(im.r - hw - 10, im.b - 44, hw, 34), 12, 0xeb101115.toInt())
        center(hot, im.r - 10 - hw / 2, im.b - 20, 18, hw - 8, 0xffffffff.toInt(), true)

        val titleColor = if (focused) accent else ink
        lines(v.title, 22, b.w - 8, true, 2).forEachIndexed { i, s ->
            line(s, b.x + 4, b.y + 206 + i * 28, 22, b.w - 8, titleColor, true)
        }
        val area = v.subtitle.ifBlank { "直播" }
        val pillW = (c.measure(area, 17, true) + 20).toInt().coerceIn(48, 120)
        val areaBox = Box(b.x + 4, b.y + 250, pillW, 30)
        c.fill(areaBox, 10, 0x1f175c94)
        center(area, areaBox.cx, b.y + 271, 17, pillW - 8, accent, true)
        line(v.creator, areaBox.r + 10, b.y + 272, 19, b.w - pillW - 20, sub)
        hit(key, b, primary) { ui.watch(v, queue, true) }
    }

    private fun popular() {
        line("热门", 48, 162, 32, 120, ink, true)
        val labels = listOf("综合热门", "全站排行", "入站必刷")
        labels.forEachIndexed { i, label ->
            button("popularMode:$i", Box(168 + i * 160, 118, 148, 52), label, on = p.popularMode == i, size = 22) { ui.setPopularMode(i) }
        }
        capsuleAction("popularRefresh", Box(1304, 118, 192, 52), "刷新", Icon.RELOAD) { ui.refresh() }
        feedContent()
    }
    private fun errorView() {
        empty(Icon.RELOAD, p.error, "检查网络连接，或从顶部打开本地片库。", "重新加载", "retry") { ui.retry() }
    }
    private fun local() {
        line("本地片库", 48, 175, 32, 200, ink, true)
        button("localTab:all", Box(264, 128, 116, 58), "全部", on = p.localTab == 0, size = 23) { ui.setLocalTab(0) }
        button("localTab:folders", Box(392, 128, 136, 58), "文件夹", on = p.localTab == 1, size = 23) { ui.setLocalTab(1) }
        val folders = ui.host.localFolders()
        button("scanFolder", Box(548, 128, 214, 58), "添加文件夹", Icon.LOCAL, size = 21, filled = true) { ui.host.act(Action.PICK_FOLDER) }
        if (folders.isNotEmpty()) {
            button("rescanFolders", Box(778, 128, 214, 58), "扫描全部", Icon.RELOAD, size = 21) { ui.host.act(Action.RESCAN_FOLDERS) }
            button("pick", Box(1008, 128, 214, 58), "打开文件", Icon.ADD, size = 21) { ui.host.act(Action.PICK) }
        } else {
            button("pick", Box(778, 128, 214, 58), "打开文件", Icon.ADD, size = 21) { ui.host.act(Action.PICK) }
        }
        pager(133)

        if (p.localTab == 0) {
            beginList(216)
            rows(p.list, 216) { i, item ->
                drawLocalRow(item, i, Box(40, 216 + i * p.pitch, 1456, 130), showFolder = true)
            }
            endList(p.list.size)
            if (p.list.isEmpty()) empty(Icon.LOCAL, "还没有本地媒体", "添加文件夹或打开一个本地视频文件。", "添加文件夹") { ui.host.act(Action.PICK_FOLDER) }
            return
        }

        if (p.selectedFolderId.isEmpty()) {
            beginList(216)
            val first = if (p.scrollY < 0) p.offset else ((maxOf(0, p.scrollY) / p.pitch).coerceAtLeast(0)) * 2
            val last = if (p.scrollY < 0) minOf(folders.size, first + p.step)
                else minOf(folders.size, (((maxOf(0, p.scrollY) + p.bottom - 216) / p.pitch) + 1) * 2)
            for (i in first until last) {
                val f = folders[i]
                val idx = if (p.scrollY < 0) i - first else i
                val b = Box(40 + (idx % 2) * 734, 216 + (idx / 2) * p.pitch, 708, 128)
                glass(b, 24)
                c.icon(Icon.LOCAL, b.x + 58, b.cy, 44, accent)
                line(f.name, b.x + 112, b.y + 53, 27, 500, ink, true)
                line("${f.count} 个媒体", b.x + 112, b.y + 96, 22, 420, sub)
                c.icon(Icon.NEXT, b.r - 44, b.cy, 28, sub)
                hit("localFolder:${f.id}", b, i == 0) { ui.openLocalFolder(f.id) }
            }
            endList(folders.size)
            if (folders.isEmpty()) empty(Icon.LOCAL, "还没有媒体文件夹", "添加文件夹后，可以在这里按目录整理和浏览本地媒体。", "添加文件夹") { ui.host.act(Action.PICK_FOLDER) }
        } else {
            val list = ui.entries(p)
            val folder = folders.firstOrNull { it.id == p.selectedFolderId }
            button("localFolderBack", Box(40, 212, 236, 58), "← 所有文件夹", size = 22) { ui.openLocalFolder("") }
            val fname = folder?.name ?: list.firstOrNull()?.folderName ?: "文件夹"
            line("$fname   ·   ${list.size} 个媒体", 296, 250, 26, 1100, ink, true)
            beginList(282)
            rows(list, 282) { i, item ->
                drawLocalRow(item, i, Box(40, 282 + i * p.pitch, 1456, 130), showFolder = false)
            }
            endList(list.size)
            if (list.isEmpty()) empty(Icon.LOCAL, "文件夹内还没有媒体", "返回文件夹列表选择其他目录，或添加新文件夹。", "添加文件夹") { ui.host.act(Action.PICK_FOLDER) }
        }
    }

    private fun drawLocalRow(item: Video, i: Int, b: Box, showFolder: Boolean) {
        val v = ui.shelf.progress(item)
        glass(b, 26)
        cover(v, Box(b.x + 13, b.y + 11, 199, 111), 17)
        val badge = if (showFolder && v.folderName.isNotEmpty()) {
            val bw = (c.measure(v.folderName, 19, true) + 28).coerceAtMost(280f).toInt()
            Box(b.r - 330 - bw, b.y + 18, bw, 36)
        } else null
        val titleWidth = if (badge != null) (badge.x - (b.x + 243) - 16).coerceAtLeast(80) else 800
        line(v.title, b.x + 243, b.y + 58, 31, titleWidth, ink, true)
        val meta = when {
            v.id == "demo" -> "1080P   ·   12 秒   ·   内置测试"
            v.position > 0 -> "已看 " + duration(v.position) + (if (v.duration > 0) "   /   " + duration(v.duration) else "")
            else -> "本地视频"
        }
        line(meta, b.x + 243, b.y + 100, 23, 760, sub)
        if (badge != null) {
            c.fill(badge, 12, 0x1a175c94)
            center(v.folderName, badge.cx, badge.y + 25, 19, badge.w - 16, accent, true)
        }
        progress(v, Box(b.x + 14, b.y + 115, 196, 6))
        hit("card:$i:${v.id}", Box(b.x, b.y, 1048, b.h), i == 0) { ui.detail(v) }
        button("localPlay:$i", Box(b.r - 296, b.cy - 35, 257, 70),
            if (v.position > 0) "3D 续播" else "3D 播放", Icon.PLAY, size = 25, filled = i == 0) { ui.play(v) }
    }
    private fun search() {
        val field = Box(48, 127, 1090, 80)
        glass(field, 40, true)
        c.icon(Icon.SEARCH, 98, 167, 36, ink)
        val value = p.query.ifEmpty { "输入关键词、拼音或 BV 号" }
        line(value, 143, 180, 30, 877, if (p.query.isEmpty()) muted else ink, true)
        hit("keyboard", Box(48, 127, 955, 80)) { ui.host.act(Action.KEYBOARD) }
        if (p.query.isNotEmpty()) circle("erase", 1058, 137, Icon.CLOSE, diameter = 60) { ui.type("") }
        button("submit", Box(1160, 127, 328, 80), "搜索视频", Icon.SEARCH, size = 29, filled = true) { ui.search(p.query) }
        line("手柄输入", 51, 285, 28, 260, ink, true)
        line("拼音联想选词，或打开系统键盘输入中文", 283, 283, 23, 677, sub)
        val rowsLetters = listOf("1234567890", "qwertyuiop", "asdfghjkl", "zxcvbnm")
        for ((i, row) in rowsLetters.withIndex()) {
            val left = 48 + when (i) { 2 -> 43; 3 -> 120; else -> 0 }
            for ((j, letter) in row.withIndex()) {
                val b = Box(left + j * 86, 317 + i * 91, 76, 78)
                val keyChar = if (p.caps) letter.uppercase() else letter.toString()
                glass(b, 20)
                center(keyChar, b.cx, b.cy + 12, 34, 68, ink, true)
                hit("key:$letter", b, i == 1 && j == 3) { ui.type(p.query + keyChar) }
            }
        }
        button("shift", Box(48, 590, 108, 78), if (p.caps) "ABC" else "abc", on = p.caps, size = 26) {
            p.caps = !p.caps; ui.host.redraw()
        }
        button("delete", Box(774, 590, 123, 78), "", Icon.DELETE, size = 34) {
            val t = p.query
            if (t.isNotEmpty()) ui.type(t.substring(0, t.offsetByCodePoints(t.length, -1)))
        }
        button("system", Box(48, 697, 297, 82), "系统键盘", Icon.KEYBOARD, size = 27) { ui.host.act(Action.KEYBOARD) }
        button("space", Box(364, 697, 331, 82), "空格", size = 26) { ui.type(p.query + " ") }
        button("bv", Box(711, 697, 186, 82), "BV", size = 28) {
            ui.type("BV"); p.caps = true; ui.host.redraw()
        }
        c.fill(Box(942, 261, 2, 527), 1, 0x1a202126)
        val suggested = p.query.isNotBlank() && p.suggestions.isNotEmpty()
        val recent = !suggested && ui.shelf.terms.isNotEmpty()
        val chips = if (suggested) p.suggestions else if (recent) ui.shelf.terms
            else listOf("海洋纪录片", "城市漫步", "航拍中国", "音乐现场", "星空延时", "山地骑行")
        line(if (suggested) "搜索联想" else if (recent) "最近搜索" else "试试这些", 986, 285, 29, 300, ink, true)
        if (recent) button("clearTerms", Box(1355, 239, 132, 58), "清空", size = 23) { ui.confirm("terms") }
        chips.take(6).forEachIndexed { i, s ->
            val b = Box(986, 317 + i * 81, 500, 68)
            glass(b, 22)
            c.icon(if (recent) Icon.HISTORY else Icon.SEARCH, b.x + 41, b.cy, 26, sub)
            line(s, b.x + 76, b.cy + 9, 25, 371, ink)
            c.icon(Icon.NEXT, b.r - 33, b.cy, 24, sub)
            hit("suggest:$i", b) { ui.search(s) }
        }
    }

    private fun detail() {
        val info = p.meta
        val v = p.selected() ?: return
        if (p.error.isNotEmpty()) { errorView(); return }
        val im = Box(48, 139, 656, 369)
        cover(v, im, 24)
        c.edge(im, 24, 0x14000000, 1f)
        if (v.duration > 0) tinyBadge(duration(v.duration), im.r - 140, im.b - 56)
        progress(v, Box(im.x + 18, im.b - 10, im.w - 36, 6))
        if (p.waiting || info == null) {
            lines(v.title, 37, 690, true, 3).forEachIndexed { i, t -> line(t, 750, 202 + 50 * i, 37, 690, ink, true) }
            line("正在加载视频信息…", 752, 446, 28, 693, sub)
            return
        }
        val title = lines(v.title, 36, 726, true, 2)
        title.forEachIndexed { i, s -> line(s, 750, 186 + i * 48, 36, 730, ink, true) }
        val byTop = if (title.size == 1) 223 else 263
        if (!v.local) {
            avatar(info.avatar, Box(752, byTop, 54, 54))
            line(v.creator, 825, byTop + 36, 26, 390, ink, true)
            line(info.published, 1285, byTop + 34, 24, 214, muted)
            line("${count(v.views)} 播放     ·     ${count(info.danmaku)} 弹幕     ·     ${v.id}", 752, byTop + 98, 23, 727, sub)
        } else {
            line(if (v.id == "demo") "PiliVR    ·    1080P  测试片" else "本地片库    ·    PICO 4 Ultra", 752, byTop + 40, 27, 707, sub)
            line(if (v.position > 0) "上次看到  " + duration(v.position) else "从头开始", 752, byTop + 100, 25, 719, accent)
        }
        val bio = info.intro.ifBlank { "暂无简介" }
        val bioTop = if (title.size == 1) 374 else 403
        lines(bio, 25, 702, false, 2).forEachIndexed { i, s -> line(s, 752, bioTop + i * 35, 25, 707, sub) }
        if (bio.length > 39) {
            line("展开简介", 752, 501, 23, 200, accent, true)
            c.icon(Icon.NEXT, 866, 492, 20, accent)
            hit("intro", Box(743, 459, 197, 60)) { ui.sub(INTRO) }
        }
        if (v.position > 0 && !v.local) {
            line("已看  " + duration(v.position), 1156, 500, 24, 333, accent, true)
        }
        val action = if (v.position > 0) "3D 续播" else "3D 播放"
        button("play3d", Box(48, 544, 323, 80), action, Icon.PLAY, primary = true, size = 30, filled = true) { ui.play(v) }
        button("play2d", Box(390, 544, 314, 80), "2D 原画", Icon.PLAY, size = 28) { ui.play(v, false) }
        val later = ui.shelf.later.any { it.id == v.id }
        val star = ui.shelf.saved.any { it.id == v.id }
        if (!v.local && !v.isLive) {
            button("later", Box(48, 648, 204, 68), if (later) "已加入稍后看" else "稍后看", Icon.CLOCK, later, size = 21) { ui.addCurrentToCloudLater() }
            button("like", Box(266, 648, 204, 68), if (p.liked) "已点赞" else "点赞", Icon.HEART, p.liked, size = 23) { ui.likeCurrentDetail() }
            button("save", Box(484, 648, 220, 68), if (star) "已收藏" else "收藏", Icon.STAR, star, size = 23) { ui.mark(v, true) }
        } else {
            button("later", Box(48, 648, 317, 68), if (later) "已加入稍后看" else "稍后看", Icon.CLOCK, later, size = 25) { ui.mark(v, false) }
            button("save", Box(383, 648, 321, 68), if (star) "已收藏" else "收藏", Icon.STAR, star, size = 25) { ui.mark(v, true) }
        }
        if (v.position > 0) button("restart", Box(48, 740, 264, 66), "从头播放", Icon.RELOAD, size = 24) { ui.play(v, restart = true) }
        line("DA2   ${o.depth}   ·   ${levels[o.level]}", if (v.position > 0) 344 else 52, 784, 24, 372, muted)
        if (v.local) {
            shortcut("depth", Box(750, 543, 737, 120), Icon.SLIDERS, "播放设置", "立体强度、估深档位和边缘效果") { ui.go(SETTINGS) }
            shortcut("ipd", Box(750, 679, 737, 133), Icon.EYE, "瞳距与立体舒适度标定", "会聚平面与眼距标定   ·   当前 " + if (o.baseline > 0) "%.1f mm".format(Locale.ROOT, o.baseline / 10f) else "跟随系统") { ui.go(SETTINGS) }
        } else {
            line("首选画质", 753, 530, 26, 144, sub, true)
            val qns = listOf(0, 64, 80, 112, 120)
            qns.forEachIndexed { i, qn ->
                val selected = ui.shelf.preference == qn
                button("qn:$qn", Box(751 + 150 * i, 548, 136, 68), qualityName(qn), on = selected, size = 22) { ui.quality(qn) }
            }
            if (info.parts.size > 1) {
                button("parts", Box(751, 649, 734, 69), "选集   ${p.part + 1} / ${info.parts.size}     ${v.subtitle}", Icon.LIST, size = 24) { ui.sub(PARTS) }
            } else line("按账号可用画质播放，实际分辨率显示在控制栏。", 752, 694, 23, 730, muted)
            button("related", Box(751, 742, 346, 67), "相关推荐", Icon.SCREEN, size = 25) { ui.sub(RELATED) }
            button("comments", Box(1113, 742, 372, 67), "热门评论", Icon.COMMENT, size = 25) { ui.sub(COMMENTS) }
        }
    }
    private fun parts() {
        val meta = p.meta ?: return
        line(meta.video.title, 50, 172, 30, 1114, ink, true)
        pager(134)
        beginList()
        rows(meta.parts, p.top) { i, it ->
            val b = Box(40 + (i % 2) * 734, p.top + (i / 2) * p.pitch, 708, 128)
            val selected = p.part == it.index - 1
            glass(b, 24, selected)
            line("P${it.index}", b.x + 27, b.y + 59, 28, 121, if (selected) accent else sub, true)
            line(it.label, b.x + 139, b.y + 57, 27, 533, ink, true)
            line(duration(it.seconds), b.x + 139, b.y + 100, 23, 270, muted)
            if (selected) c.icon(Icon.PLAY, b.r - 52, b.y + 91, 28, accent)
            hit("part:${it.index}", b, selected) { ui.part(it.index - 1) }
        }
        endList(meta.parts.size)
    }
    private fun intro() {
        val meta = p.meta ?: return
        line(meta.video.title, 50, 175, 31, 1141, ink, true)
        val list = lines(meta.intro, 28, 1318)
        val step = 14
        p.introLines = list.size
        pager(133, list.size, step, prev = { p.number--; ui.host.redraw() }, next = { p.number++; ui.host.redraw() })
        glass(Box(40, 212, 1456, 1020), 28)
        if (p.scrollY < 0) list.drop(p.number * step).take(step).forEachIndexed { i, s -> line(s, 96, 290 + i * 48, 28, 1320, ink) }
        else {
            beginList()
            rows(list, 290) { i, s -> line(s, 96, 290 + i * 48, 28, 1320, ink) }
            endList(list.size)
        }
    }
    private fun comments() {
        val hasRetry = p.error.isNotEmpty() && p.replies.isNotEmpty()
        line(p.meta?.video?.title.orEmpty(), 51, 174, 30, if (hasRetry) 980 else 1146, ink, true)
        pager(134)
        if (hasRetry) button("retry", Box(1051, 131, 185, 58), "重试", Icon.RELOAD, size = 23, on = true) { ui.retry() }
        if (p.error.isNotEmpty() && p.replies.isEmpty()) { errorView(); return }
        if (p.replies.isEmpty()) {
            if (p.waiting) center("加载评论中…", 768, 467, 32, 1100, sub)
            else empty(Icon.COMMENT, "还没有评论", "返回详情继续观看。", "返回详情") { ui.back() }
        }
        beginList()
        rows(p.replies, p.top) { i, it ->
            val y = p.top + i * p.pitch
            glass(Box(40, y, 1456, 189), 24)
            line(it.author, 80, y + 52, 26, 857, accent, true)
            line(count(it.likes) + " 赞", 1241, y + 53, 22, 196, muted)
            lines(it.text, 24, 1341, n = 3).forEachIndexed { j, t -> line(t, 80, y + 96 + j * 35, 24, 1338, ink) }
        }
        endList(p.replies.size)
    }
    private fun shortcut(key: String, b: Box, icon: Icon, title: String, desc: String, primary: Boolean = false, fn: () -> Unit) {
        glass(b, 26)
        c.icon(icon, b.x + 60, b.cy, 32, accent)
        line(title, b.x + 120, b.cy - 2, 28, b.w - 190, ink, true)
        line(desc, b.x + 120, b.cy + 34, 22, b.w - 190, sub)
        c.icon(Icon.NEXT, b.r - 45, b.cy, 28, muted)
        hit(key, b, primary, fn)
    }
    private fun profile() {
        val b = Box(40, 126, 1456, 178)
        c.gradient(b, 30, 0xe8ffffff.toInt(), 0xbae6f1f3.toInt(), true)
        c.edge(b, 30, 0xd8ffffff.toInt(), 1.5f)
        avatar(m?.avatar.orEmpty(), Box(84, 158, 114, 114))
        line(m?.name ?: "访客", 234, 208, 39, 797, ink, true)
        line(if (m == null) "本机片单和播放进度可直接使用" else "已登录哔哩哔哩   ·   UID ${m.id}", 235, 258, 24, 837, sub)
        if (m == null) button("signIn", Box(1154, 178, 276, 74), "扫码登录", Icon.ACCOUNT, filled = true, size = 27) { ui.signIn() }
        else button("signOut", Box(1177, 178, 250, 74), "退出账号", Icon.EXIT, size = 25) { ui.confirm("logout") }
        val by = ui.shelf.history.firstOrNull()
        shortcut("history", Box(40, 330, 709, 140), Icon.HISTORY, "观看历史", by?.title ?: "找回最近播放的影片", true) { ui.go(HISTORY) }
        shortcut("saved", Box(787, 330, 709, 140), Icon.STAR, "我的收藏", "本机 ${ui.shelf.saved.size} 部   ·   B 站收藏夹") { ui.go(SAVED) }
        shortcut("queue", Box(40, 490, 709, 140), Icon.SAVED, "稍后看", "本机 ${ui.shelf.later.size} 部   ·   B 站稍后看") { ui.go(LATER) }
        shortcut("files", Box(787, 490, 709, 140), Icon.LOCAL, "本地片库", "已选 ${ui.host.files().count { it.id != "demo" }} 部   ·   打开其他视频") { ui.go(LOCAL) }
        shortcut("preferences", Box(40, 650, 709, 140), Icon.SLIDERS, "播放设置", "DA2、瞳距标定与边缘效果") { ui.go(SETTINGS) }
        shortcut("about", Box(787, 650, 709, 140), Icon.PLAY, "关于 PiliVR", "操作指南   ·   版本 0.5.1") { ui.go(ABOUT) }
    }

    private fun meters(value: Int) = String.format(Locale.ROOT, "%.1f m", value / 10f)
    private fun sectionBanner(x: Int, title: String, subtitle: String, a: Int, z: Int) {
        val b = Box(x, 116, 712, 80)
        c.gradient(b, 24, a, z, true)
        c.edge(b, 24, 0x66ffffff, 1.2f)
        line(title, x + 28, 168, 30, 360, 0xffffffff.toInt(), true)
        val sw = (c.measure(subtitle, 20, false) + 36).toInt()
        val pill = Box(b.r - 24 - sw, 133, sw, 46)
        c.fill(pill, 23, 0x24ffffff)
        center(subtitle, pill.cx, 163, 20, sw - 16, 0xffffffff.toInt())
    }

    private fun settings() {
        val edgeMode = ui.shelf.edgeMode
        val fade = ui.shelf.fadeStrength
        sectionBanner(40, "PiliPlus 设置", "片源 · 播放 · 账号", 0xff2b3b4d.toInt(), 0xff3f586e.toInt())
        sectionBanner(784, "PiliVR 设置", "实时 3D · 光学标定", 0xff175c94.toInt(), 0xff258b9c.toInt())

        glass(Box(40, 208, 712, 146), 28)
        line("画质选项", 64, 246, 26, 300, ink, true)
        val qns = listOf(0, 64, 80, 112, 120)
        qns.forEachIndexed { i, qn ->
            val selected = ui.shelf.preference == qn
            button("quality:$qn", Box(64 + i * 135, 266, 124, 58), qualityName(qn), on = selected, size = 21) { ui.quality(qn) }
        }
        line("实际画质取决于账号权限与片源", 64, 345, 19, 640, muted)

        glass(Box(40, 368, 712, 136), 28)
        line("片源立体格式", 64, 406, 26, 300, ink, true)
        val stereoLabels = listOf("自动 3D", "2D", "Full-SBS", "Half-SBS", "上下 3D")
        StereoFormat.entries.forEachIndexed { i, format ->
            button("stereo:${format.code}", Box(64 + i * 135, 422, 124, 58), stereoLabels[i],
                on = ui.shelf.stereoFormat == format.code, size = 19) { ui.setStereoFormat(format.code) }
        }

        glass(Box(40, 518, 712, 148), 28)
        line("播放倍速与连播", 64, 556, 25, 280, ink, true)
        button("autoNext", Box(560, 530, 168, 48), if (ui.shelf.autoNext) "自动连播·开" else "自动连播·关",
            on = ui.shelf.autoNext, size = 19) { ui.setAutoNext(!ui.shelf.autoNext) }
        val speeds = listOf(0.5f, 0.75f, 1.0f, 1.25f, 1.5f, 2.0f)
        val speedLabels = listOf("0.5x", "0.75x", "1.0x", "1.25x", "1.5x", "2.0x")
        speeds.forEachIndexed { i, rate ->
            button("speed:$i", Box(64 + i * 110, 592, 102, 52), speedLabels[i],
                on = abs(ui.shelf.playbackRate - rate) < 0.01f, size = 20) { ui.setPlaybackRate(rate) }
        }

        glass(Box(40, 680, 712, 250), 28)
        line("B 站弹幕设置", 64, 716, 25, 300, ink, true)
        line("弹幕开关", 64, 772, 17, 68, sub, true)
        button("dm:on", Box(136, 742, 62, 48), "开启", on = ui.shelf.danmakuEnabled, size = 17) { ui.setDanmakuEnabled(true) }
        button("dm:off", Box(204, 742, 62, 48), "关闭", on = !ui.shelf.danmakuEnabled, size = 17) { ui.setDanmakuEnabled(false) }
        line("区域", 274, 772, 17, 38, sub, true)
        val dmAreas = listOf(0.25f, 0.50f, 0.75f, 1.0f)
        val dmAreaLabels = listOf("1/4", "半屏", "3/4", "满屏")
        dmAreas.forEachIndexed { i, area ->
            button("dmArea:$i", Box(316 + i * 103, 742, 95, 48), dmAreaLabels[i],
                on = abs(ui.shelf.danmakuArea - area) < 0.05f, size = 18) {
                if (!ui.shelf.danmakuEnabled) ui.setDanmakuEnabled(true)
                ui.setDanmakuArea(area)
            }
        }
        line("字号", 64, 835, 17, 38, sub, true)
        val dmScales = listOf(0.75f, 1.0f, 1.25f)
        val dmScaleLabels = listOf("小", "标准", "大")
        dmScales.forEachIndexed { i, scale ->
            button("dmScale:$i", Box(106 + i * 70, 804, 64, 48), dmScaleLabels[i],
                on = abs(ui.shelf.danmakuFontScale - scale) < 0.05f, size = 18) { ui.setDanmakuFontScale(scale) }
        }
        line("透明度", 318, 835, 17, 54, sub, true)
        val dmAlphas = listOf(0.50f, 0.70f, 0.85f, 1.0f)
        val dmAlphaLabels = listOf("50%", "70%", "85%", "100%")
        dmAlphas.forEachIndexed { i, alpha ->
            button("dmAlpha:$i", Box(376 + i * 88, 804, 80, 48), dmAlphaLabels[i],
                on = abs(ui.shelf.danmakuAlpha - alpha) < 0.05f, size = 17) { ui.setDanmakuAlpha(alpha) }
        }
        line("速度", 64, 897, 17, 38, sub, true)
        val dmSpeeds = listOf(0.75f, 1.0f, 1.25f)
        val dmSpeedLabels = listOf("慢", "标准", "快")
        dmSpeeds.forEachIndexed { i, speed ->
            button("dmSpeed:$i", Box(106 + i * 112, 866, 102, 48), dmSpeedLabels[i],
                on = abs(ui.shelf.danmakuSpeed - speed) < 0.05f, size = 18) { ui.setDanmakuSpeed(speed) }
        }

        glass(Box(40, 944, 712, 136), 28)
        line("音画偏移微调", 64, 982, 26, 260, ink, true)
        line("范围 -100 ～ +100 ms", 476, 980, 20, 252, muted)
        button("offset:minus", Box(64, 998, 200, 58), "−10 ms", size = 23) {
            ui.setAudioOffsetMs((ui.shelf.audioOffsetMs - 10).coerceIn(-100, 100))
        }
        button("offset:plus", Box(528, 998, 200, 58), "+10 ms", size = 23) {
            ui.setAudioOffsetMs((ui.shelf.audioOffsetMs + 10).coerceIn(-100, 100))
        }
        center(if (ui.shelf.audioOffsetMs > 0) "+${ui.shelf.audioOffsetMs} ms" else "${ui.shelf.audioOffsetMs} ms",
            396, 1037, 28, 240, accent, true)

        glass(Box(40, 1094, 712, 138), 28)
        line("通用与帮助", 64, 1132, 26, 300, ink, true)
        button("about", Box(64, 1144, 320, 64), "操作指南", Icon.LIST, size = 23) { ui.go(ABOUT) }
        button("exit", Box(408, 1144, 320, 64), "退出播放器", Icon.EXIT, size = 23) { ui.confirm("exit") }

        glass(Box(784, 208, 712, 248), 28)
        line("实时 3D 引擎", 808, 248, 26, 172, ink, true)
        line("Depth Anything V2", 986, 248, 21, 270, accent, true)
        button("ldiMode", Box(1268, 218, 204, 48), "双层轮廓 LDI", on = o.ldiMode != 0, size = 19) { ui.host.act(Action.LDI_MODE, if (o.ldiMode != 0) 0 else 1) }
        line("估深分辨率", 808, 286, 22, 240, sub, true)
        val dw = (664 - (Cinema.depths.size - 1) * 12) / Cinema.depths.size
        Cinema.depths.forEachIndexed { i, n ->
            val active = o.depth == n
            val h = Cinema.depthHeight(n)
            button("depth:$n", Box(808 + i * (dw + 12), 294, dw, 52), "$n×$h", on = active, size = 21) { ui.host.act(Action.QUALITY, n) }
        }
        line("立体强度", 808, 380, 22, 240, sub, true)
        levels.forEachIndexed { i, name ->
            button("level:$i", Box(808 + i * 169, 388, 157, 56), name, on = o.level == i, size = 22) { ui.host.act(Action.LEVEL, i) }
        }

        glass(Box(784, 468, 712, 180), 28)
        line("空间深度与帧率增强", 808, 504, 26, 280, ink, true)
        button("contentPreset", Box(1096, 478, 180, 48), "动漫优化", on = o.contentPreset != 0, size = 19) {
            ui.host.act(Action.CONTENT_PRESET, if (o.contentPreset != 0) 0 else 1)
        }
        button("hudMask", Box(1288, 478, 184, 48), "HUD 隔离", on = o.hudMask, size = 19) {
            ui.host.act(Action.HUD_MASK, if (o.hudMask) 0 else 1)
        }
        line("空间深度", 808, 542, 22, 160, sub, true)
        line("${o.spaceDepth}%", 968, 542, 22, 120, accent, true)
        button("decoupledDepth", Box(1180, 532, 140, 54), "高帧省电", on = o.decoupledDepth, size = 19) { ui.host.act(Action.DECOUPLED_DEPTH, if (o.decoupledDepth) 0 else 1) }
        val motionLabel = when { !o.interpolate -> "插帧 关"; o.ecoMotion -> "省电 40 帧"; else -> "插帧 2 倍" }
        button("interpolate", Box(1332, 532, 140, 54), motionLabel, on = o.interpolate, size = 19) { ui.host.act(Action.INTERPOLATE) }
        val sdRail = Box(808, 562, 356, 12)
        c.fill(sdRail, 6, 0x2e202126)
        val sdW = ((sdRail.w - 12) * (o.spaceDepth - 75) / 60f).roundToInt().coerceIn(0, sdRail.w - 12)
        if (sdW > 0) c.fill(Box(sdRail.x, sdRail.y, sdW, sdRail.h), 6, 0xff7cc4cf.toInt())
        c.fill(Box(sdRail.x + sdW - 10, sdRail.cy - 10, 20, 20), 10, 0xffffffff.toInt())
        line("3D 明显程度 ${if (o.spaceDepth < 90) "收敛" else if (o.spaceDepth < 108) "标准" else "明显"}  ·  异步估深${if (o.decoupledDepth) "，高帧视频隔帧提交" else "，逐帧提交"}", 808, 626, 20, 600, muted)
        hit("spaceDepth", Box(808, 540, 356, 54)) { ui.host.act(Action.SPACE_DEPTH, o.spaceDepth) }

        glass(Box(784, 660, 712, 196), 28)
        line("显示档位", 808, 700, 24, 104, ink, true)
        Cinema.displayPresets.forEachIndexed { i, p ->
            button("displayPreset:${p.eye}", Box(916 + i * 168, 666, 156, 48), p.label,
                on = p.matches(o.eye, o.playbackHz), size = 19) { ui.host.act(Action.DISPLAY_PRESET, p.action) }
        }
        button("display", Box(1252, 666, 220, 48), "分辨率与刷新率", Icon.SCREEN, size = 19) { ui.host.act(Action.DISPLAY) }
        button("edge:glass", Box(808, 720, 144, 50), "玻璃框", on = edgeMode == EdgeMode.GLASS, size = 21) { ui.setEdgeMode(EdgeMode.GLASS) }
        button("edge:fade", Box(964, 720, 144, 50), "渐隐", on = edgeMode == EdgeMode.FADE, size = 21) { ui.setEdgeMode(EdgeMode.FADE) }
        button("curvedScreen", Box(1124, 720, 166, 50), "曲面巨幕", on = o.curvedScreen, size = 21) { ui.host.act(Action.CURVED_SCREEN, if (o.curvedScreen) 0 else 1) }
        button("headParallax", Box(1302, 720, 170, 50), "空间微视差", on = o.headParallax, size = 21) { ui.host.act(Action.HEAD_PARALLAX, if (o.headParallax) 0 else 1) }
        line("渐隐强度", 808, 806, 22, 220, ink, true)
        line(String.format(Locale.ROOT, "%d%%", (fade * 100).roundToInt()), 1330, 806, 24, 142, accent, true)
        val rail = Box(808, 818, 520, 12)
        c.fill(rail, 6, 0x2e202126)
        val ratio = ((fade - 0.08f) / 0.37f).coerceIn(0f, 1f)
        val fillW = (rail.w * ratio).roundToInt()
        if (fillW > 0) c.fill(Box(rail.x, rail.y, fillW, rail.h), 6, 0xff7cc4cf.toInt())
        val knobX = rail.x + fillW
        c.fill(Box(knobX - 12, rail.cy - 12, 24, 24), 12, 0xffffffff.toInt())
        c.edge(Box(knobX - 12, rail.cy - 12, 24, 24), 12, 0x557f9ea8, 1.5f)
        hit("fadeStrength", Box(808, 792, 520, 56)) { ui.setFadeStrength(fade) }

        glass(Box(784, 868, 712, 364), 28)
        line("瞳距与立体舒适度标定", 808, 906, 26, 460, ink, true)
        val sysIpd = o.systemIpdTenths.takeIf { it > 0 } ?: 640
        val r = if (o.baseline > 0 && o.systemIpdTenths > 0) o.baseline.toFloat() / o.systemIpdTenths else 1f
        val effScore = r * (o.spaceDepth / 100f) + o.convBias * 0.04f
        val comfortable = effScore <= 1.12f
        val comfortLabel = if (comfortable) "✓ 舒适融合区" else "立体较强"
        val comfortW = (c.measure(comfortLabel, 19, true) + 32).roundToInt()
        val comfortBox = Box(1472 - comfortW, 878, comfortW, 38)
        c.fill(comfortBox, 19, if (comfortable) 0x1e188a55 else 0x22d97706)
        center(comfortLabel, comfortBox.cx, comfortBox.cy + 7, 19, comfortW - 16,
            if (comfortable) 0xff136f45.toInt() else 0xffb45309.toInt(), true)
        line("物理镜片 ${if (o.systemIpdTenths > 0) "%.1f mm".format(Locale.ROOT, o.systemIpdTenths / 10f) else "读取中"}   ·   虚拟眼距 ${if (o.baseline > 0) "%.1f mm".format(Locale.ROOT, o.baseline / 10f) else "跟随系统"}",
            808, 944, 21, 664, sub)
        button("ipdPreset:0", Box(808, 964, 212, 50), "护眼柔和",
            on = o.convBias <= -2 && o.baseline > 0 && o.baseline < sysIpd, size = 22) { ui.host.act(Action.IPD_PRESET, 0) }
        button("ipdPreset:1", Box(1034, 964, 212, 50), "跟随系统",
            on = o.baseline == 0 && o.convBias == 0, size = 22) { ui.host.act(Action.IPD_PRESET, 1) }
        button("ipdPreset:2", Box(1260, 964, 212, 50), "影院立体",
            on = o.convBias >= 1 && o.baseline > sysIpd, size = 22) { ui.host.act(Action.IPD_PRESET, 2) }

        line("会聚平面", 808, 1066, 22, 110, sub, true)
        button("conv:minus", Box(930, 1034, 178, 50), "← 推远护眼", size = 21) {
            ui.host.act(Action.CONV_BIAS, (o.convBias - 1).coerceIn(-3, 3))
        }
        center(when { o.convBias < 0 -> "推远 ${o.convBias}"; o.convBias > 0 -> "出屏 +${o.convBias}"; else -> "标准 0" },
            1200, 1066, 22, 180, accent, true)
        button("conv:plus", Box(1294, 1034, 178, 50), "增强出屏 →", size = 21) {
            ui.host.act(Action.CONV_BIAS, (o.convBias + 1).coerceIn(-3, 3))
        }
        line("久看易累可点「推远护眼」，想更立体可点「增强出屏」", 808, 1118, 20, 664, muted)
        button("ipd", Box(808, 1144, 344, 64), "双眼对齐标定板", Icon.EYE, size = 23, filled = true) { ui.host.act(Action.IPD) }
        button("ipdSys", Box(1168, 1144, 304, 64), "调节物理瞳距", Icon.SLIDERS, size = 23) { ui.host.act(Action.IPD_SYSTEM) }
    }
    private fun account() {
        glass(Box(40, 320, 1456, 720), 32)
        line("用手机扫码登录", 110, 436, 42, 705, ink, true)
        val list = listOf("控制中心 → 投屏 → 投至浏览器", "电脑打开投屏地址，点击「建立投屏」", "在头显允许投屏，用哔哩哔哩扫码确认")
        for ((i, s) in list.withIndex()) {
            val y = 544 + i * 75
            c.fill(Box(114, y - 33, 46, 46), 23, 0x1a175c94)
            center((i + 1).toString(), 137, y, 24, 38, accent, true)
            line(s, 180, y + 1, 27, 647, ink)
        }
        line("仅投到自己的屏幕，登录后记得结束投屏。", 114, 782, 23, 725, muted)
        button("guest", Box(114, 835, 278, 68), "继续浏览", Icon.BACK, size = 24) { ui.back() }
        val qr = p.qr
        val b = Box(898, 378, 424, 424)
        if (qr != null) {
            c.fill(b, 24, 0xffffffff.toInt())
            c.code(qr.link, b)
            hit("enlargeQR", b, true) { ui.confirm("qrZoom") }
            val state = if (p.status == LoginStatus.SCANNED) "已扫码，请在手机上确认" else "点击放大二维码"
            center(state, b.cx, 862, 28, 601, accent, true)
        } else {
            c.fill(b, 28, 0xffffffff.toInt())
            c.edge(b, 28, 0x30ffffff, 1.5f)
            c.icon(Icon.ACCOUNT, b.cx, b.y + 112, 92, sub)
            val expired = p.status == LoginStatus.EXPIRED
            val authorized = p.status == LoginStatus.SUCCESS
            val label = when {
                p.waiting -> if (authorized) "正在确认账号…" else "正在生成…"
                authorized -> "等待账号同步"
                p.error.isNotEmpty() -> "需要重新扫码"
                expired -> "二维码已过期"
                else -> "哔哩哔哩"
            }
            center(label, b.cx, if (authorized) b.y + 180 else b.y + 225, 29, 379, ink, true)
            if (!p.waiting && authorized) {
                button("recheck", Box(b.x + 58, b.y + 211, 308, 74), "重新确认", primary = true, filled = true, size = 27) { ui.verifyAgain() }
                button("createQR", Box(b.x + 58, b.y + 300, 308, 70), "重新扫码", size = 24) { ui.code() }
            } else if (!p.waiting) button("createQR", Box(b.x + 58, b.y + 278, 308, 74),
                if (expired || p.error.isNotEmpty()) "重新生成" else "生成二维码", primary = true, filled = true, size = 26) { ui.code() }
            center(p.error.ifBlank { if (authorized) "无需再次扫码" else "无需在头显上输入密码" }, b.cx, 862, 24, 660, sub)
        }
    }
    private fun about() {
        glass(Box(40, 358, 1456, 700), 32)
        emblem(100, 440)
        line("0.5.1", 348, 450, 28, 204, sub)
        line("PICO 4 Ultra     ·     OpenXR     ·     DA2", 742, 448, 27, 705, accent, true)
        c.fill(Box(100, 495, 1336, 2), 1, 0x1a202126)
        val help = listOf("扳机 / 按下摇杆" to "指向并点击。点画面显隐控制栏，按住列表拖动",
            "拨动摇杆" to "浏览时上下滚动列表；播放时左右拨动回退 5 秒 / 快进 10 秒",
            "A / X　·　B / Y" to "确认当前选项　·　逐级返回",
            "移动和远近" to "拖底部横条，前后移动手臂，或按住抓握键前后推摇杆",
            "调整大小" to "拖动窗口四角。播放时先点画面显示控制栏",
            "菜单 / PICO 键" to "菜单键打开设置，长按 PICO 键重置视野")
        help.forEachIndexed { i, t ->
            line(t.first, 104, 558 + i * 64, 26, 320, ink, true)
            line(t.second, 448, 558 + i * 64, 26, 925, sub)
        }
        button("exit", Box(1102, 915, 315, 75), "退出播放器", Icon.EXIT, size = 26) { ui.confirm("exit") }
        line("片单和搜索记录仅存于本机。账号列表只读。", 104, 967, 23, 946, muted)
    }

    private fun modal() {
        hits.clear()
        c.clearLenses()
        c.fill(frame, 50, 0x3d10151f)
        if (p.dialog == "qrZoom" && p.qr != null) {
            c.fill(frame, 50, 0xeef7f6f2.toInt())
            val tile = Box(427, full.cy - 341, 682, 682)
            c.fill(tile, 24, 0xffffffff.toInt())
            c.code(p.qr!!.link, tile)
            hit("shrinkQR", tile, true) { ui.back() }
            circle("cancel", 1400, full.cy - 316, Icon.CLOSE) { ui.back() }
            center(if (p.status == LoginStatus.SCANNED) "已扫码，请在手机上确认" else "用哔哩哔哩扫一扫  ·  点二维码缩小",
                768, tile.b + 90, 29, 1200, ink, true)
            return
        }
        if (p.dialog == "topics") {
            val panel = Box(208, full.cy - 226, 1120, 452)
            c.gradient(panel, 36, 0xfffbfaf8.toInt(), 0xfff0f2f3.toInt())
            c.edge(panel, 36, 0xffffffff.toInt(), 2f)
            line("选择感兴趣的主题", 272, panel.y + 96, 36, 785, ink, true)
            circle("cancel", 1200, panel.y + 38, Icon.CLOSE) { ui.back() }
            Portal.topics.forEachIndexed { i, t ->
                val active = p.query == t
                button("topic:$i", Box(272 + 253 * (i % 4), panel.y + 154 + (i / 4) * 112, 234, 86),
                    t.ifEmpty { "为你推荐" }, on = active, size = 28) { ui.topic(t) }
            }
            return
        }
        val b = Box(385, full.cy - 168, 766, 336)
        c.gradient(b, 36, 0xfffbfaf8.toInt(), 0xffeff2f4.toInt())
        c.edge(b, 36, 0xffffffff.toInt(), 2f)
        val labels = when (p.dialog) {
            "history" -> "清除本机观看历史？" to "B 站账号中的历史会保留。"
            "terms" -> "清空最近搜索？" to "只会清除这台头显上的搜索记录。"
            "logout" -> "退出当前账号？" to "这台头显的本机片单和播放记录会保留。"
            "exit" -> "退出 PiliVR？" to "已播放的进度会保存到本机。"
            else -> "正在准备播放…" to "正在获取可用的视频和音频轨道"
        }
        center(labels.first, 768, b.y + 96, 36, 701, ink, true)
        center(labels.second, 768, b.y + 157, 25, 708, sub)
        if (ui.resolving) button("cancel", Box(629, b.y + 209, 278, 74), "取消", primary = true, filled = true) { ui.back() }
        else {
            button("cancel", Box(462, b.y + 209, 291, 74), "取消", primary = true) { ui.back() }
            button("accept", Box(781, b.y + 209, 291, 74), "确认", filled = true) { ui.accept() }
        }
    }

    fun draw(): List<Hit> {
        c.backdropLight(frame, ui.shelf.edgeMode, ui.shelf.fadeStrength)
        header()
        if (p.route != HOME) c.fill(Box(40, 103, 1456, 1), 0, 0x1a202126)
        when (p.route) {
            HOME -> home()
            LIVE -> live()
            PARTITION -> partition()
            POPULAR -> popular()
            LOCAL -> local()
            SEARCH -> search()
            DETAIL -> detail()
            PARTS -> parts()
            INTRO -> intro()
            COMMENTS -> comments()
            PROFILE -> profile()
            SETTINGS -> settings()
            ACCOUNT -> account()
            ABOUT -> about()
            else -> grid()
        }
        if (ui.resolving || p.dialog.isNotEmpty()) modal()
        if (ui.message.isNotEmpty()) {
            val w = (c.measure(ui.message, 25, true) + 92).toInt().coerceIn(360, 1356)
            val b = Box(768 - w / 2, full.h - 116, w, 72)
            c.fill(b, 36, 0xed242326.toInt())
            c.edge(b, 36, 0x40ffffff, 1.2f)
            center(ui.message, 768, full.h - 70, 25, w - 26, 0xffffffff.toInt(), true)
        }
        hits.firstOrNull { it.key == p.focus && !it.key.startsWith("card:") }?.let {
            c.edge(it.box, min(24, it.box.h / 2), 0x99246bd6.toInt(), 2.2f)
        }
        if (!ui.resolving && p.dialog.isEmpty()) {
            c.edge(frame, 50, if (ui.shelf.edgeMode == EdgeMode.GLASS) 0xb8ffffff.toInt() else 0x44ffffff, 2f)
            c.fill(Box(692, full.h - 24, 152, 6), 3, 0x42282732)
        }
        return hits
    }
}
