package dev.pilivr.zipplayer

import dev.pilivr.zipplayer.Route.*
import org.json.JSONObject

object PortalTest {
    @JvmStatic fun main(args:Array<String>) {
        val h=TestHost()
        val u=h.ui
        val fake=h.fixture
        fun tap(key:String) = h.tap(key)
        fun route(r:Route) = check(u.page.route==r) { "Expected $r, got ${u.page.route}" }
        fun back() = u.back()
        h.locals=(1..10).map {Video("content://media/external/video/media/$it","视频 $it","本地片库")} + h.locals
        u.show()
        route(HOME)
        tap("tab:PARTITION");route(PARTITION)
        check(u.page.regionId==1 && u.page.list.isNotEmpty() && u.page.columns==4)
        tap("region:4");check(u.page.regionId==4 && fake.regionCalls.last().first==4)
        tap("tab:LIVE");route(LIVE)
        check(u.page.list.size==12 && u.page.list.all{it.isLive})
        tap("card:0")
        check(h.last?.isLive==true && h.lastTracks?.isLive==true && fake.liveStreamCalls.isNotEmpty())
        u.closeTheater();h.last=null
        tap("tab:HOME");route(HOME)
        val stale=u.targets.first{it.key=="hero:play"}.id
        tap("tab:POPULAR")
        route(POPULAR)
        u.click(stale)
        check(h.last==null)
        val seenIds=linkedSetOf<String>()
        repeat(26) {
            u.targets.filter{it.key.startsWith("card:")}.forEach{seenIds+=it.key.substringAfterLast(":")}
            u.scroll(173)
        }
        check(seenIds.toList()==(1..34).map{fake.video(it).id}) { "Unexpected 34-item scroll feed (${seenIds.size})" }
        u.go(POPULAR);u.scroll(652)
        val card15=u.targets.firstOrNull{it.key.endsWith(":${fake.video(15).id}")}
            ?: run { u.scroll(326);u.targets.firstOrNull{it.key.endsWith(":${fake.video(15).id}")} }
        checkNotNull(card15) { "Card for item 15 not visible on POPULAR" }
        u.click(card15.id);h.redraw()
        route(DETAIL)
        check(u.page.seed?.id==fake.video(15).id)
        tap("intro");route(INTRO);tap("next");tap("prev");back()
        tap("comments");route(COMMENTS);tap("next");tap("prev");back()
        tap("related");route(RELATED);tap("card:1");route(DETAIL);back();back()
        tap("parts");route(PARTS);tap("next");tap("part:10")
        route(DETAIL)
        check(u.page.part==9)
        tap("save");tap("later")
        tap("qn:64");tap("play3d")
        check(fake.lastCid==1509L && fake.pref==64 && h.stereo && h.start==0L)
        val item=checkNotNull(h.last)
        u.hide()
        u.shelf.record(item,86260,1259000,false)
        u.show()
        tap("play2d")
        check(h.start==86000L && !h.stereo && fake.lastCid==1509L)
        tap("restart");check(h.start==0L && h.stereo)
        tap("parts");tap("prev");tap("part:1");tap("play3d")
        check(fake.lastCid==1500L && h.start==0L)
        back();route(POPULAR);check(u.page.scrollY>=0)
        tap("tab:HOME")
        check(u.hero(u.page)?.part==10)
        tap("hero:play");check(h.start==86000L && fake.lastCid==1509L)
        println("PASS 34 entries across uneven feeds, back stack, detail, parts, 3D/2D/restart, resume and exact CID")
        tap("search")
        route(SEARCH)
        tap("key:h");tap("key:a");tap("key:i")
        h.tick()
        check(fake.lastQuery=="hai")
        tap("suggest:1");route(RESULTS)
        check(u.page.query=="海洋")
        tap("edit");route(SEARCH)
        tap("erase")
        tap("bv");tap("key:a");check(u.page.query=="BVA")
        tap("delete");check(u.page.query=="BV")
        u.type("https://www.bilibili.com/video/BV1GJ411x7h7/")
        tap("submit");route(DETAIL)
        check(u.page.seed?.id=="BV1GJ411x7h7")
        back()
        u.type("空")
        tap("submit");route(RESULTS);tap("empty");route(SEARCH)
        u.type("")
        tap("clearTerms");tap("cancel");check(u.shelf.terms.isNotEmpty())
        tap("clearTerms");tap("accept");check(u.shelf.terms.isEmpty())
        tap("system");check(h.action==Action.KEYBOARD)
        tap("tab:HOME")
        tap("local");route(LOCAL)
        check(u.page.step==7 && u.page.visible(u.page.list).size==7)
        tap("pick");check(h.action==Action.PICK)
        tap("next")
        check(u.page.number==1 && u.page.visible(u.page.list).size==4)
        tap("localPlay:3")
        check(h.last?.id=="demo" && h.stereo)
        tap("prev");tap("card:5");tap("play2d")
        check(h.last?.id?.endsWith("/6")==true && !h.stereo)
        back();route(LOCAL)
        tap("settings");route(SETTINGS)
        checkIpdSettingsCard(u)
        val depthTrack=u.targets.first { it.key=="spaceDepth" }
        check(depthTrack.id==Portal.SPACE_DEPTH_TRACK_ID)
        check(u.drag(depthTrack.id,depthTrack.box.r,1) && h.option.spaceDepth==135)
        check(u.drag(depthTrack.id,depthTrack.box.x,2) && h.option.spaceDepth==75)
        h.redraw()
        for(n in Cinema.depths) {tap("depth:$n");check(h.option.depth==n)}
        for(n in 0..3) {tap("level:$n");check(h.option.level==n)}
        tap("ipdPreset:0");check(h.action==Action.IPD_PRESET && h.option.convBias==-2 && h.option.baseline>0)
        tap("ipdPreset:1");check(h.action==Action.IPD_PRESET && h.option.baseline==0 && h.option.convBias==0)
        tap("conv:minus");check(h.action==Action.CONV_BIAS && h.option.convBias==-1)
        tap("conv:plus");check(h.action==Action.CONV_BIAS && h.option.convBias==0)
        tap("ipd");check(h.action==Action.IPD)
        tap("ipdSys");check(h.action==Action.IPD_SYSTEM)
        tap("about");route(ABOUT);tap("exit");tap("cancel")
        println("PASS search keyboard, suggestions, BV URL, empty state, 11 local entries (7+4 pages) and player settings")

        val prefs=Shelf(h.memory)
        check(prefs.preference==64 && prefs.history.single().position==86L && prefs.later.single().part==10 && prefs.saved.single().id==item.id)
        check(h.memory.map.values.none{it.contains("example.invalid")})
        tap("profile");route(PROFILE)
        tap("history");route(HISTORY);tap("card:0");tap("play3d");check(h.start==86000L);back()
        tap("clear");tap("accept")
        check(u.shelf.history.isEmpty() && h.action==Action.CLEAR_HISTORY)
        back();tap("saved");route(SAVED);tap("card:0");tap("save");back()
        check(u.page.list.isEmpty())
        tap("tab:LATER");route(LATER);tap("card:0");tap("later");back()
        check(u.page.list.isEmpty())
        tap("tab:FOLLOW");route(FOLLOW);tap("signIn");route(ACCOUNT)
        check(fake.qrCalls==0 && fake.queries.none {it.route in Portal.accountPages})
        tap("createQR");check(fake.qrCalls==1)
        tap("enlargeQR");check(u.page.dialog=="qrZoom");tap("shrinkQR");back()
        h.tick();check(fake.scans==0)
        tap("signIn");tap("createQR");tap("enlargeQR")
        h.tick();check(u.page.status==LoginStatus.SCANNED)
        h.tick();route(FOLLOW)
        check(u.member!=null && u.page.list.isNotEmpty())
        tap("tab:LATER");tap("cloud");route(CLOUD_LATER);tap("device");route(LATER)
        tap("profile");tap("history");tap("cloud");route(CLOUD_HISTORY);tap("device");route(HISTORY);back()
        tap("saved");tap("cloud");route(FOLDERS)
        tap("next");tap("folder:9");route(FAVORITES)
        tap("profile");tap("signOut");tap("cancel");check(fake.logoutCalls==0)
        tap("signOut");tap("accept");route(HOME);check(fake.logoutCalls==1 && u.member==null)
        println("PASS local persistence, independent lists, simulated QR states, member pages and logout")
        check(h.pages.size==Route.entries.size) {"Not visited: "+(Route.entries-h.pages)}
        u.key(7);check(u.page.focus=="hero:play")
        u.key(7);check(u.page.focus=="hero:later")
        u.key(5);check(u.shelf.later.isNotEmpty())
        u.key(2);check(u.page.dialog=="exit");u.key(2);check(u.page.dialog=="")
        h.option=h.option.copy(current="测试视频",audio=true);h.redraw()
        tap("return");check(h.action==Action.RESUME)
        tap("settings");tap("ipd");check(h.action==Action.IPD)
        u.key(10);check(h.action==Action.RESUME)
        for(size in listOf(1536,1920,2400,2880)) {
            val bmp=h.paint(size);check(bmp.width==size && bmp.height==size*7/8)
        }
        println("PASS ${h.pages.size} routes · ${h.layouts} state renders · ${h.hits} validated hit regions · 1920/2400/2880")
        h.done()
        java.io.File("build/targets-v050.txt").writeText((h.geometry+scrolling()).joinToString("\n"))
        regressions()
        pilivrB()
        nightMode()
        cinema()
        login()
        asynchronous()
        detailSync()
        coverCache()
        data()
        piliPlusAlignmentTests()
        // Last in this test JVM. HTTPS is replaced with an offline fixture.
        LoginFlowTest.run()
    }

    private fun nightMode() {
        val h = TestHost()
        val u = h.ui
        fun backgroundLevel(): Int {
            val image = h.paint()
            // The gap below the scrolling viewport, above the drag handle.
            val color = java.awt.Color(image.getRGB(760, 1316))
            image.flush()
            return (color.red + color.green + color.blue) / 3
        }
        fun switch(key: String, night: Boolean) {
            val page = u.page
            val scroll = page.scrollY
            val layouts = h.layouts
            u.click(u.targets.single { it.key == key }.id)
            check(h.layouts > layouts) { "$key did not request an immediate redraw" }
            check(u.page === page && page.scrollY == scroll) { "$key reset the current view" }
            check(u.shelf.nightMode == night && Shelf(h.memory).nightMode == night) { "$key did not persist" }
        }
        fun checkSettingsLabels() {
            val canvas = AwtSurface({ null }, 768)
            val labels = mutableListOf<String>()
            val spy = object : Surface2D by canvas {
                override fun text(s: String, x: Float, baseline: Float, size: Int, color: Int, bold: Boolean) {
                    labels.add(s)
                }
            }
            try { u.draw(spy) } finally { canvas.close(); canvas.image.flush() }
            check(labels.containsAll(listOf("浅色模式", "夜间模式", "搜索")))
            check(labels.none { it.endsWith("…") }) { "Truncated settings labels: ${labels.filter { it.endsWith("…") }}" }
        }
        u.show()
        check(!u.shelf.nightMode && u.scroll(210) && u.page.scrollY == 210)
        val light = backgroundLevel()
        switch("nightMode", true)
        check(backgroundLevel() < light / 2) { "Night mode did not dim the browser" }
        h.tap("settings")
        val darkSettings = backgroundLevel()
        checkSettingsLabels()
        switch("theme:light", false)
        checkSettingsLabels()
        check(backgroundLevel() > darkSettings * 2) { "Settings did not return to light mode" }
        switch("theme:night", true)
        u.back()
        check(u.page.route == HOME && u.page.scrollY == 210 && backgroundLevel() < light / 2)
        switch("nightMode", false)
        check(backgroundLevel() == light) { "Original browser brightness was not restored" }
        h.done()
        println("PASS night mode header and settings, persistence, redraw, brightness and scroll retention")
    }

    private fun coverCache() {
        val dir = java.nio.file.Files.createTempDirectory("pilivr-covers").toFile()
        try {
            val original = "https://i0.hdslb.com/fixture.jpg"
            val thumbnail = "$original@480w_270h_1c.webp"
            val calls = mutableListOf<String>()
            val cache = CoverCache(dir) { url ->
                calls += url
                if (url == original) "valid".toByteArray() else "bad".toByteArray()
            }
            fun load(url: String) = cache.load(url) { String(it).takeIf { value -> value == "valid" } }
            check(load(original) == "valid" && calls == listOf(thumbnail, original))
            val file = dir.listFiles()!!.single()
            check(file.readText() == "valid" && load(original) == "valid" && calls.size == 2)
            file.writeText("corrupt")
            check(load(original) == "valid" && file.readText() == "valid" && calls.size == 4)
            val query = "$original?token=fixture"
            check(load(query) == null && calls.last() == query && dir.listFiles()!!.size == 1)
            check(load("content://local/video") == null && calls.size == 5)
            val fallback = CoverCache(dir) { url ->
                if (url != original) throw Problem("thumbnail unavailable")
                "valid".toByteArray()
            }
            file.delete()
            check(fallback.load(original) { String(it) } == "valid")
        } finally {
            dir.deleteRecursively()
        }
        println("PASS cover cache hits, corrupt files, invalid thumbnails, original URL fallback and local exclusion")
    }

    private fun detailSync() {
        val h = TestHost()
        val ui = h.ui
        val api = h.fixture
        api.signed = true
        val v = api.video(11)
        api.likedAids += v.aid
        ui.show()
        ui.detail(v)
        check(ui.page.liked)
        h.async = true
        fun runJob() = h.jobs.removeFirst()()
        fun reloadLike(fail: Boolean, expected: Boolean, redraw: Boolean) {
            ui.refresh()
            runJob() // detail
            val count = h.layouts
            api.unreachable = fail
            runJob() // hasLiked
            api.unreachable = false
            check(ui.page.liked == expected && h.layouts == count + (if (redraw) 1 else 0))
        }
        reloadLike(fail = true, expected = true, redraw = false)
        reloadLike(fail = false, expected = true, redraw = false)
        api.likedAids.clear()
        reloadLike(fail = false, expected = false, redraw = true)

        // A full shelf also exercises loss of the last entry on a failed add.
        repeat(160) { ui.shelf.toggle(api.video(1000 + it), false) }
        fun checkFailure() {
            val before = ui.shelf.later.toList()
            val persisted = h.memory.get("later")
            ui.addCurrentToCloudLater()
            ui.addCurrentToCloudLater()
            check(h.jobs.size == 1) { "Duplicate cloud request" }
            runJob()
            check(ui.shelf.later == before && h.memory.get("later") == persisted)
        }
        api.failCloudLater = true
        checkFailure() // add rejected
        api.failCloudLater = false
        api.unreachable = true
        checkFailure() // timeout
        api.unreachable = false
        ui.addCurrentToCloudLater()
        runJob()
        check(ui.shelf.later.size == 160 && Shelf(h.memory).later.first().id == v.id)
        ui.shelf.toggle(api.video(9000), false)
        api.failCloudLater = true
        checkFailure() // remove rejected, preserve position
        api.failCloudLater = false
        api.unreachable = true
        checkFailure()
        api.unreachable = false
        ui.addCurrentToCloudLater()
        runJob()
        check(Shelf(h.memory).later.none { it.id == v.id })

        ui.addCurrentToCloudLater()
        val old = h.jobs.removeFirst()
        ui.mark(v, false)
        ui.mark(v, false)
        val hint = ui.message
        old()
        check(ui.shelf.later.none { it.id == v.id } && ui.message == hint)

        ui.addCurrentToCloudLater()
        val late = h.jobs.removeFirst()
        val calls = api.cloudLaterCalls.size
        ui.confirm("logout")
        ui.accept()
        late()
        check(ui.member == null && ui.shelf.later.none { it.id == v.id } && api.cloudLaterCalls.size == calls)
        h.async = false
        ui.detail(v)
        ui.addCurrentToCloudLater()
        check(ui.shelf.later.first().id == v.id && api.cloudLaterCalls.size == calls)
        h.done()
        println("PASS detail status, redraws, duplicate cloud updates, persistence, failures and logout")
    }

    private fun regressions() {
        // P3-1: sample: entries are gone from local videos.
        check(!Video("sample:06_reference", "对照图").local) { "sample: must not be local" }
        check(Video("demo", "demo").local && Video("content://media/v/1", "视频").local)

        // P0-5: Local Folders tab is a 2-column layout with matching paging and scroll limit.
        val hf = TestHost()
        val uf = hf.ui
        uf.show()
        hf.locals = (0 until 21).map { i -> Video("content://folders/$i", "文件 $i", "目录 $i") } + hf.locals
        hf.folders = (0 until 21).map { i -> LocalFolder("lf$i", "目录 $i", 1, listOf("content://folders/$i")) }
        uf.go(LOCAL)
        uf.setLocalTab(1)
        check(uf.page.localTab == 1 && uf.page.selectedFolderId.isEmpty())
        check(uf.page.columns == 2) { "Local folders must use 2 columns, got ${uf.page.columns}" }
        check(uf.page.step % uf.page.columns == 0) { "Local folders step must align to 2 columns: ${uf.page.step}" }
        val page1 = uf.targets.filter { it.key.startsWith("localFolder:") }.map { it.key }
        check(page1.isNotEmpty() && page1.size <= uf.page.step) { "Unexpected folder page size ${page1.size} (step=${uf.page.step})" }
        uf.more(1)
        val page2 = uf.targets.filter { it.key.startsWith("localFolder:") }.map { it.key }
        check(page2.isNotEmpty() && (page1.first() != page2.first() || uf.page.scrollY >= 0)) { "Folder page 2 repeated page 1" }
        uf.scroll(100000)
        val expectedLimit = maxOf(0, ((21 + 1) / 2 - uf.page.step / 2) * uf.page.pitch)
        check(uf.page.scrollY == uf.page.limit(21) && uf.page.scrollY == expectedLimit) {
            "Folder scroll limit mismatch: scrollY=${uf.page.scrollY} limit=${uf.page.limit(21)} expected=$expectedLimit"
        }
        val scrolled = uf.targets.filter { it.key.startsWith("localFolder:") }
        check(scrolled.isNotEmpty() && scrolled.all { it.box.b <= uf.page.bottom && it.box.y >= 216 }) {
            "Scrolled folder targets escaped viewport: ${scrolled.map { it.box }}"
        }
        uf.openLocalFolder("lf0")
        check(uf.page.columns == 1)
        uf.openLocalFolder("")
        check(uf.page.columns == 2)
        hf.done()

        // P1-13: closeTheater() cancels an in-flight resolution and clears resolving.
        val ht = TestHost()
        val ut = ht.ui
        ht.async = true
        ut.show(false)
        val films = listOf(ht.fixture.video(1), ht.fixture.video(2))
        ut.openTheater(films[0], films, true)
        check(ut.theater.active && ut.resolving)
        ut.closeTheater()
        check(!ut.theater.active && !ut.resolving) { "closeTheater left resolving=true" }
        val queued = ht.jobs.toList()
        ht.jobs.clear()
        queued.forEach { it() }
        check(ht.last == null) { "Stale theater stream started after closeTheater" }
        ht.done()

        // P1-15: Page.selected() preserves local resume position from seed/shelf.
        val hl = TestHost()
        val ul = hl.ui
        ul.show()
        val local = Video("content://local/resume/9", "本地续播", "本地片库", duration = 600, cid = 42L, position = 0)
        ul.shelf.record(local, 123000L, 600000L, false)
        ul.detail(local)
        check(ul.page.selected()?.position == 123L) { "Detail selected lost local resume: ${ul.page.selected()?.position}" }
        val direct = Page(DETAIL, seed = local.copy(position = 125L)).apply {
            meta = Info(local.copy(position = 0L), emptyList())
        }
        check(direct.selected()?.position == 125L) { "Page.selected replaced local seed position with ${direct.selected()?.position}" }
        hl.done()

        // P1-14: Bili.stream with quality=0 requests Auto (not capped at qn=80).
        checkBiliAutoQuality()
        println("PASS regressions: P3-1 local video types, P0-5 2-column folders, P1-13 closeTheater resolving, P1-15 local resume, P1-14 Auto quality")
    }

    private fun checkBiliAutoQuality() {
        val javaBin = java.io.File(System.getProperty("java.home"), "bin/java").absolutePath
        val proc = ProcessBuilder(javaBin, "-Dfile.encoding=UTF-8", "-cp", System.getProperty("java.class.path"),
            "dev.pilivr.zipplayer.BiliStreamProbe").redirectErrorStream(true).start()
        val output = proc.inputStream.bufferedReader(Charsets.UTF_8).readText()
        check(proc.waitFor(60, java.util.concurrent.TimeUnit.SECONDS) && proc.exitValue() == 0) {
            "Bili.stream quality=0 probe failed: $output"
        }
    }

    private fun checkIpdSettingsCard(u: Portal) {
        val keys = u.targets.map { it.key }.toSet()
        check("display" in keys && "align" !in keys) { "Expected render settings and only the current IPD controls" }
        val required = listOf("ipdPreset:0", "ipdPreset:1", "ipdPreset:2", "conv:minus", "conv:plus", "ipd", "ipdSys")
        val boxes = required.map { key ->
            val t = u.targets.firstOrNull { it.key == key } ?: error("Missing $key on SETTINGS")
            t.box
        }
        for ((i, a) in boxes.withIndex()) {
            check(a.x >= 0 && a.y >= 0 && a.r <= 1536 && a.b <= 1344 && a.w >= 48 && a.h >= 48) { "Bad IPD card box ${required[i]} $a" }
            for (j in i + 1 until boxes.size) {
                val b = boxes[j]
                check(a.x >= b.r || b.x >= a.r || a.y >= b.b || b.y >= a.b) {
                    "Overlapping IPD card targets: ${required[i]} $a vs ${required[j]} $b"
                }
            }
        }
    }

    private fun pilivrB() {
        for ((w, eh) in listOf(1536 to 1344, 1920 to 1680, 2400 to 2100, 2880 to 2520)) {
            val s = AwtSurface({ null }, w)
            check(s.image.width == w && s.image.height == eh) { "AwtSurface($w) -> ${s.image.width}x${s.image.height}" }
            s.close()
        }
        val h = TestHost()
        val u = h.ui
        fun checkNoPhotoTargets(label: String) {
            val bad = u.targets.map { it.key }.filter {
                it.startsWith("photo:") || it == "hero:coverPhoto" || it.startsWith("detailPhoto") || it.startsWith("lb:")
            }
            check(bad.isEmpty()) { "Unexpected photo/lightbox targets on $label: $bad" }
        }
        fun checkPanelHits(boxes: List<List<Int>>, w: Int, height: Int, label: String, minH: Int = 48) {
            for ((i, t) in boxes.withIndex()) {
                check(t[1] >= 0 && t[2] >= 0 && t[3] <= w && t[4] <= height && t[3] - t[1] >= 48 && t[4] - t[2] >= minH) { "Bad $label hit $t" }
                for ((j, r) in boxes.withIndex()) if (i != j) {
                    check(t[1] >= r[3] || r[1] >= t[3] || t[2] >= r[4] || r[2] >= t[4]) { "Overlap $label $t $r" }
                }
            }
        }

        // 1. Home 4x3 = 12 cards at exact coordinates, zero photo/lightbox targets anywhere.
        u.show()
        check(u.page.route == HOME)
        val cards = u.targets.filter { it.key.startsWith("card:") }
        check(cards.size == 12) { "Expected 12 visible cards on Home, got ${cards.size}" }
        check(cards.map { it.box.x }.toSet() == setOf(40, 408, 776, 1144)) { "Unexpected Home x: ${cards.map { it.box.x }.toSet()}" }
        check(cards.map { it.box.y }.toSet() == setOf(358, 676, 994)) { "Unexpected Home y: ${cards.map { it.box.y }.toSet()}" }
        check(cards.all { it.box.w >= 48 && it.box.h >= 48 && it.box.b <= 1344 })
        checkNoPhotoTargets("HOME")
        check(u.targets.none { it.key == "prev" || it.key == "next" }) { "Pager targets present on HOME" }
        check(u.targets.count { it.key == "tab:PARTITION" } == 1) { "Expected single partition tab target in header" }
        val partTab = u.targets.first { it.key == "tab:PARTITION" }
        check(partTab.box.y in 22..84) { "partition tab target not inside top header capsule: ${partTab.box}" }
        check(u.targets.any { it.key == "tab:LIVE" }) { "Expected live tab target in header" }
        check(u.targets.none { it.key == "topics" }) { "Stale topics target still present in header" }
        check(u.targets.first { it.key == "refresh" }.box.r == 1496) { "refresh capsule not right-aligned to 1496" }
        h.tap("tab:POPULAR")
        check(u.page.route == POPULAR)
        h.tap("tab:PARTITION")
        check(u.page.route == PARTITION && u.page.dialog.isEmpty()) { "Header partition from POPULAR failed: ${u.page.route}, dialog=${u.page.dialog}" }
        h.tap("tab:HOME")
        check(u.page.route == HOME && u.page.dialog.isEmpty())
        val homeCardsAfter = u.targets.filter { it.key.startsWith("card:") }
        check(homeCardsAfter.size == 12 && homeCardsAfter.map { it.box.y }.toSet() == setOf(358, 676, 994)) { "Home 4x3 grid changed after partition roundtrip" }

        // 2. ScrollMemory preserved across Home -> Detail -> Back.
        check(u.scroll(210) && u.page.scrollY == 210)
        h.tap("card:1")
        check(u.page.route == DETAIL)
        checkNoPhotoTargets("DETAIL")
        u.back()
        check(u.page.route == HOME && u.page.scrollY == 210) { "ScrollMemory lost on back: ${u.page.scrollY}" }

        // 3. Multi-folder Local Library: all tab, folders tab, drill in, back to folder list, rescan.
        val f1v = (1..4).map { Video("content://media/f1/$it", "电影合集第 $it 部", "4K 电影合集", duration = 3600, folderId = "f1", folderName = "4K 电影合集") }
        val f2v = (1..3).map { Video("content://media/f2/$it", "航拍纪录第 $it 集", "航拍纪录片", duration = 1800, folderId = "f2", folderName = "航拍纪录片") }
        val single = Video("content://media/single/1", "单文件测试短片", "本地片库", duration = 300)
        h.locals = f1v + f2v + listOf(single)
        h.folders = listOf(
            LocalFolder("f1", "4K 电影合集", f1v.size, f1v.map { it.id }),
            LocalFolder("f2", "航拍纪录片", f2v.size, f2v.map { it.id })
        )
        u.go(LOCAL)
        check(u.page.route == LOCAL)
        check(u.page.localTab == 0)
        check(u.page.list.toSet() == h.locals.toSet() && u.entries(u.page).size == h.locals.size)
        check(u.page.visible(u.page.list).size == 7)
        checkNoPhotoTargets("LOCAL all")
        h.tap("localTab:folders")
        check(u.page.localTab == 1 && u.page.selectedFolderId.isEmpty())
        check(u.targets.any { it.key == "localFolder:f1" } && u.targets.any { it.key == "localFolder:f2" })
        check(u.targets.count { it.key.startsWith("localFolder:") } == 2)
        h.tap("localFolder:f1")
        check(u.page.localTab == 1 && u.page.selectedFolderId == "f1")
        check(u.entries(u.page).map { it.id }.toSet() == f1v.map { it.id }.toSet() && u.entries(u.page).size == 4)
        u.back()
        check(u.page.route == LOCAL && u.page.localTab == 1 && u.page.selectedFolderId.isEmpty())
        check(u.targets.any { it.key == "localFolder:f1" } && u.targets.any { it.key == "localFolder:f2" })
        h.tap("localTab:all")
        check(u.page.localTab == 0 && u.page.selectedFolderId.isEmpty() && u.page.list.size == h.locals.size)
        h.tap("rescanFolders")
        check(h.action == Action.RESCAN_FOLDERS)
        h.act(Action.REMOVE_FOLDER, 0)
        check(h.action == Action.REMOVE_FOLDER)

        // 4. Split Settings page: PiliPlus + PiliVR controls and Shelf/Option persistence.
        h.tap("settings")
        check(u.page.route == SETTINGS)
        checkNoPhotoTargets("SETTINGS")
        h.tap("quality:120"); check(u.shelf.preference == 120)
        h.tap("stereo:3"); check(u.shelf.stereoFormat == StereoFormat.HALF_SBS.code)
        h.tap("offset:plus"); h.tap("offset:plus"); check(u.shelf.audioOffsetMs == 20)
        h.tap("offset:minus"); check(u.shelf.audioOffsetMs == 10)
        for (n in Cinema.depths) { h.tap("depth:$n"); check(h.option.depth == n) }
        h.tap("depth:518"); check(h.option.depth == 518)
        for (n in 0..3) { h.tap("level:$n"); check(h.option.level == n) }
        h.tap("level:2"); check(h.option.level == 2)
        val depthTrack = u.targets.first { it.key == "spaceDepth" }
        check(depthTrack.id == 199 && depthTrack.id == Portal.SPACE_DEPTH_TRACK_ID)
        check(u.drag(199, depthTrack.box.r, 1) && h.option.spaceDepth == 135)
        check(u.drag(199, depthTrack.box.x, 1) && h.option.spaceDepth == 75)
        check(u.drag(199, depthTrack.box.x + depthTrack.box.w / 2, 1) && h.option.spaceDepth in 104..106)
        h.tap("display"); check(h.action == Action.DISPLAY)
        fun verifyDisplaySwitch() {
            for ((eye,hz) in listOf(1920 to 72, 2400 to 90)) {
                val before=h.option
                h.tap("displayPreset:$eye")
                check(h.action==Action.DISPLAY_PRESET && h.option==before.copy(eye=eye,playbackHz=hz))
            }
        }
        verifyDisplaySwitch()
        h.tap("interpolate"); check(h.action == Action.INTERPOLATE && h.option.interpolate && !h.option.ecoMotion)
        verifyDisplaySwitch()
        h.tap("interpolate"); check(h.option.interpolate && h.option.ecoMotion)
        verifyDisplaySwitch()
        h.tap("interpolate"); check(!h.option.interpolate && !h.option.ecoMotion)
        check(h.option.eye==2400 && h.option.playbackHz==90)
        run {
            check(!h.option.curvedScreen && h.option.headParallax && h.option.decoupledDepth && h.option.ldiMode == 0)
            check(h.option.contentPreset == 0 && !h.option.hudMask) { "contentPreset and hudMask must default to OFF" }
            val rightCards = listOf(Box(784, 208, 712, 248), Box(784, 468, 712, 180),
                Box(784, 660, 712, 196), Box(784, 868, 712, 364))
            for (key in listOf("curvedScreen", "headParallax", "decoupledDepth", "ldiMode", "contentPreset", "hudMask")) {
                val t = u.targets.firstOrNull { it.key == key } ?: error("Missing $key on SETTINGS")
                check(t.box.x >= 808 && t.box.r <= 1472) { "$key outside right settings x bounds: ${t.box}" }
                check(rightCards.any { c -> t.box.x >= c.x && t.box.r <= c.r && t.box.y >= c.y && t.box.b <= c.b }) {
                    "$key outside right settings glass cards: ${t.box}"
                }
            }
            h.tap("curvedScreen"); check(h.action == Action.CURVED_SCREEN && h.option.curvedScreen)
            h.tap("curvedScreen"); check(h.action == Action.CURVED_SCREEN && !h.option.curvedScreen)
            h.tap("headParallax"); check(h.action == Action.HEAD_PARALLAX && !h.option.headParallax)
            h.tap("headParallax"); check(h.action == Action.HEAD_PARALLAX && h.option.headParallax)
            h.tap("decoupledDepth"); check(h.action == Action.DECOUPLED_DEPTH && !h.option.decoupledDepth)
            h.tap("decoupledDepth"); check(h.action == Action.DECOUPLED_DEPTH && h.option.decoupledDepth)
            h.tap("ldiMode"); check(h.action == Action.LDI_MODE && h.option.ldiMode == 1)
            h.tap("ldiMode"); check(h.action == Action.LDI_MODE && h.option.ldiMode == 0)
            h.tap("contentPreset"); check(h.action == Action.CONTENT_PRESET && h.option.contentPreset == 1)
            h.tap("contentPreset"); check(h.action == Action.CONTENT_PRESET && h.option.contentPreset == 0)
            h.tap("hudMask"); check(h.action == Action.HUD_MASK && h.option.hudMask)
            h.tap("hudMask"); check(h.action == Action.HUD_MASK && !h.option.hudMask)
            val all = u.targets
            for ((i, a) in all.withIndex()) {
                for (b in all.drop(i + 1)) {
                    check(a.box.x >= b.box.r || b.box.x >= a.box.r || a.box.y >= b.box.b || b.box.y >= a.box.b) {
                        "Overlapping SETTINGS targets: ${a.key} ${a.box} vs ${b.key} ${b.box}"
                    }
                }
            }
        }
        h.tap("edge:glass"); check(u.shelf.edgeMode == EdgeMode.GLASS && h.option.edgeMode == EdgeMode.GLASS)
        h.tap("edge:fade"); check(u.shelf.edgeMode == EdgeMode.FADE && h.option.edgeMode == EdgeMode.FADE)
        val fadeTrack = u.targets.first { it.key == "fadeStrength" }
        check(fadeTrack.id == 198 && fadeTrack.id == Portal.FADE_TRACK_ID)
        check(u.drag(198, fadeTrack.box.r, 1) && kotlin.math.abs(u.shelf.fadeStrength - 0.45f) < 0.01f)
        check(u.drag(198, fadeTrack.box.x, 2) && kotlin.math.abs(u.shelf.fadeStrength - 0.08f) < 0.01f)
        h.tap("edge:glass"); check(u.shelf.edgeMode == EdgeMode.GLASS)
        checkIpdSettingsCard(u)
        h.tap("ipd"); check(h.action == Action.IPD)
        h.tap("ipdSys"); check(h.action == Action.IPD_SYSTEM)
        val reloaded = Shelf(h.memory)
        check(reloaded.edgeMode == EdgeMode.GLASS && kotlin.math.abs(reloaded.fadeStrength - 0.08f) < 0.01f &&
            reloaded.stereoFormat == StereoFormat.HALF_SBS.code && reloaded.audioOffsetMs == 10 && reloaded.preference == 120)

        // 5. Symmetric 3-Pane Theater: Playlist, Quick Settings, toggleSettings independence, Dock.
        u.go(HOME)
        u.openTheater(h.locals.first(), h.locals, true)
        check(u.snapshot().filmVisible && u.snapshot().playlistVisible && u.snapshot().dockVisible)
        check(!u.snapshot().settingsVisible)
        val (plImg, plRaw) = h.paintPlaylist(420)
        check(plImg.width == 420 && plImg.height == 820)
        val plBoxes = plRaw.toList().chunked(5)
        check(plBoxes.any { it[0] == Cinema.DOCK_HOME } && plBoxes.any { it[0] == Cinema.DOCK_TOGGLE_LIST } && plBoxes.any { it[0] == 5000 })
        checkPanelHits(plBoxes, 420, 820, "playlist")
        plImg.flush()

        val dockState = NowPlaying("测试片", 12000, 60000, false, false, false, "测试提示", 518, 2, 0, 2400, 90, 1920, 1080, false,
            edgeMode = EdgeMode.FADE.code, fadeStrength = 0.16f, playlistOpen = true, stereoFormat = 3, audioOffsetMs = 10)
        val (ssImg, ssRaw) = h.paintSideSettings(dockState, 420)
        check(ssImg.width == 420 && ssImg.height == 820)
        val ssBoxes = ssRaw.toList().chunked(5)
        val ssIds = ssBoxes.map { it[0] }.toSet()
        val expectedSsIds = buildSet {
            add(Cinema.OPTIONS)
            add(Cinema.NIGHT_MODE)
            addAll((0..3).map { Cinema.STRENGTH + it })
            addAll(Cinema.depths)
            addAll((0..4).map { Cinema.STEREO_FORMAT_BASE + it })
            addAll((0..2).map { Cinema.INSPECT + it })
            addAll(Cinema.interpActions)
            addAll(Cinema.displayActions)
            add(Cinema.LDI_MODE); add(Cinema.CONTENT_PRESET); add(Cinema.HUD_MASK)
            addAll((0..2).map { Cinema.CAPTIONS + it })
            addAll((0..4).map { Cinema.PLAYBACK_RATE_BASE + it })
            addAll((0..3).map { Cinema.DANMAKU_AREA_BASE + it })
            add(Cinema.AUDIO_OFFSET_LESS); add(Cinema.AUDIO_OFFSET_MORE)
            add(Cinema.SCREEN); add(Cinema.CALIBRATE)
        }
        check(ssIds.containsAll(expectedSsIds)) { "Side settings missing ids: ${expectedSsIds - ssIds}" }
        for (p in Cinema.displayPresets) {
            check(Cinema.displayPresetForEye(p.eye)==p && Cinema.displayPreset(p.action)==p)
            check(Cinema.navigate(true,p.action,9,2,true,false)==Cinema.SCREEN)
        }
        check(Cinema.displayPresetForEye(2880)==null && Cinema.displayPreset(Cinema.INTERPOLATE)==null)
        check(Cinema.navigate(true, Cinema.SCREEN, 9, 2, true, false) == Cinema.CALIBRATE)
        check(Cinema.navigate(true, Cinema.CALIBRATE, 8, 2, true, false) == Cinema.SCREEN)
        check(Cinema.LDI_MODE + 1 !in ssIds) { "Side settings must not keep legacy LDI_MODE+1 pill" }
        for (id in listOf(Cinema.LDI_MODE, Cinema.CONTENT_PRESET, Cinema.HUD_MASK)) {
            val b = ssBoxes.first { it[0] == id }
            check(b[4] - b[2] >= 40) { "Quality enhancement pill height below 40: $b" }
        }
        val calBox = ssBoxes.first { it[0] == Cinema.CALIBRATE }
        check(calBox[3] - calBox[1] >= 380) { "CALIBRATE button is not full width: $calBox" }
        checkPanelHits(ssBoxes, 420, 820, "sideSettings", minH = 40)
        ssImg.flush()

        u.toggleSettings()
        check(u.snapshot().settingsVisible && u.snapshot().playlistVisible && h.option.settingsOpen)
        u.togglePlaylist()
        check(u.snapshot().settingsVisible && !u.snapshot().playlistVisible && h.option.settingsOpen)
        u.toggleSettings()
        check(!u.snapshot().settingsVisible && !u.snapshot().playlistVisible && !h.option.settingsOpen)
        u.togglePlaylist()
        check(!u.snapshot().settingsVisible && u.snapshot().playlistVisible)
        u.toggleSettings(true)
        u.setFocusMode(true)
        check(!u.snapshot().settingsVisible && !u.snapshot().playlistVisible && !u.snapshot().dockVisible)
        u.setFocusMode(false)
        check(u.snapshot().settingsVisible && u.snapshot().playlistVisible)
        u.toggleSettings(false)
        u.closeTheater()
        check(!u.theater.active)

        u.openTheater(h.locals.first(), h.locals, true)
        val (dockImg, dockRaw) = h.paintDock(dockState, 1536)
        check(dockImg.width == 1536 && dockImg.height == 640)
        val dockBoxes = dockRaw.toList().chunked(5)
        val expectedDockIds = setOf(Cinema.DOCK_HOME, Cinema.DOCK_TOGGLE_LIST, Cinema.DOCK_EDGE_GLASS,
            Cinema.DOCK_EDGE_FADE, Cinema.DOCK_PASSTHROUGH, Cinema.DOCK_LOCAL, Cinema.FLAT, Cinema.MAP, Cinema.OPTIONS,
            Cinema.DOCK_FOCUS, Cinema.PLAY, Cinema.SEEK, Cinema.DOCK_DANMAKU)
        check(dockBoxes.map { it[0] }.toSet() == expectedDockIds) { "Dock ids mismatch: ${dockBoxes.map { it[0] }}" }
        checkPanelHits(dockBoxes, 1536, 640, "dock")
        dockImg.flush()
        check(Cinema.seekRatio(Cinema.DOCK_SEEK_L, true) == 0f && Cinema.seekRatio(Cinema.DOCK_SEEK_R, true) == 1f)
        u.closeTheater()
        check(!u.theater.active && u.page.route == HOME)
        h.done()
        println("PASS PiliVR-B: 4x3 Home (12 cards, no photo/lb targets), ScrollMemory, multi-folder Local, split Settings persistence, symmetric Theater (420x820 Playlist + 420x820 SideSettings + 1536x640 Dock), independent settingsVisible")
    }

    private fun scrolling():Set<String>{
        val h=TestHost()
        val u=h.ui
        h.locals=(1..12).map{Video("content://media/external/video/media/$it","本地 $it","测试")}+h.locals
        h.requestCode=true
        u.show()
        val header=u.targets.first{it.key=="tab:POPULAR"}.box
        val stale=u.targets.first{it.key.startsWith("card:0:")}.id
        check(u.scroll(243)&&u.page.scrollY==243)
        check(u.targets.first{it.key=="tab:POPULAR"}.box==header)
        check(u.targets.first{it.key.startsWith("card:0:")}.box.y==358-243)
        u.click(stale)
        check(u.page.route==HOME && h.last==null)
        u.scroll(230)
        check(u.targets.none{it.key=="hero:play"})
        check(u.targets.first{it.key.startsWith("card:0:")}.box.y==u.page.top)
        h.tap("card:3");check(u.page.route==DETAIL)
        val id=u.page.seed?.id
        h.tap("intro");check(u.scroll(162)&&u.page.scrollY==162)
        u.scroll(100000);check(u.page.scrollY==u.page.limit(u.page.introLines))
        u.back()
        h.tap("parts");check(u.scroll(161))
        u.scroll(5000);h.tap("part:13")
        check(u.page.part==12&&u.page.seed?.id==id)
        h.tap("comments");check(u.scroll(203)&&u.page.scrollY==203);u.back()
        u.back()
        check(u.page.route==HOME&&u.page.scrollY==473)
        u.scroll(-473);check(u.page.scrollY==0)
        h.tap("tab:POPULAR")
        val seen=mutableSetOf<String>()
        repeat(26){
            val items=u.targets.filter{it.key.startsWith("card:")}
            for(t in items){
                check(t.box.y>=u.page.top&&t.box.b<=u.page.bottom&&t.box.h>=48)
                seen.add(t.key.substringAfterLast(":"))
            }
            u.scroll(173)
        }
        check(seen==(1..34).map{h.fixture.video(it).id}.toSet())
        check(u.page.scrollY==u.page.limit(34))
        u.scroll(-10000);check(u.page.scrollY==0)
        h.tap("local");u.scroll(60)
        check(u.targets.first{it.key.startsWith("card:0:")}.box.y==216)
        u.scroll(2000);h.tap("localPlay:12")
        check(h.last?.id=="demo")
        h.tap("profile");h.tap("signIn")
        check(h.fixture.qrCalls==1&&u.page.qr!=null)
        h.tap("enlargeQR");check(!u.scroll(60))
        u.back();u.back();h.tick();check(h.fixture.scans==0)
        h.done()
        println("PASS clipped/anchored targets, stale click rejection, scroll restore, 34 items, local list, parts, comments, intro, automatic QR and cancel")
        return h.geometry
    }
    private fun cinema(){
        val a=AwtSurface({null},640)
        val state=NowPlaying("片名",2000,80000,false,false,false,"",518,2,0,2880,90,1920,1080,false)
        val file=java.io.File("build/cinema-targets-v050.txt")
        val lines=mutableListOf<String>()
        for(open in listOf(false,true)){
            val view=state.copy(expanded=open)
            val boxes=Cinema.draw(a,view).toList().chunked(5)
            check(boxes.size==if(open)20+Cinema.depths.size else 8)
            check((boxes.any { it[0] == Cinema.NIGHT_MODE }) == open)
            check(Cinema.draw(a,view.copy(nightMode=true)).toList().chunked(5)==boxes)
            lines+=boxes.flatten().joinToString(" ")
            val ids=boxes.map{it[0]}.toSet()
            val visited=mutableSetOf(Cinema.navigate(open,0,0,2))
            repeat(12){
                for(id in visited.toList()){
                    check(Cinema.navigate(open,id,0,2)==id)
                    for(k in 6..9)visited.add(Cinema.navigate(open,id,k,2))
                }
            }
            check(visited==ids-Cinema.SEEK)
            if(open){
                check(view.copy(screen=1920,playbackHz=0,hz=72).displayIndex==-1)
                check(view.copy(screen=2400,playbackHz=72,hz=90).displayIndex==-1)
                for((index,p) in Cinema.displayPresets.withIndex()) {
                    val paused=view.copy(screen=p.eye,playbackHz=p.hz,paused=true,hz=90,ecoMotion=true)
                    check(paused.displayIndex==index && paused.motionIndex==2)
                    val lenses=mutableListOf<Box>()
                    val spy=object:Surface2D by a {
                        override fun lens(b:Box,track:Int):Boolean{lenses.add(b);return true}
                    }
                    check(Cinema.draw(spy,paused).toList().chunked(5)==boxes)
                    val target=boxes.single{it[0]==p.action}
                    check(lenses.size==6 && lenses.any{it.x>=target[1] && it.r<=target[3] && it.y>=target[2] && it.b<=target[4]})
                }
            }
            for(d in Cinema.depths)for(s in 0..3)for(i in 0..2) for(caption in 0..2){
                val current=view.copy(depth=d,strength=s,inspection=i,captions=caption,interpolate=caption!=1,ecoMotion=caption==2)
                val selected=mutableListOf<Pair<Box,Int>>()
                val spy=object:Surface2D by a{
                    override fun lens(b:Box,track:Int):Boolean{selected.add(b to track);return true}
                }
                check(Cinema.draw(spy,current).toList().chunked(5)==boxes)
                if(open){
                    check(selected.size==5&&selected.map{it.second}.distinct().size==5)
                    for((index,id)in listOf(Cinema.STRENGTH+s,d,Cinema.INSPECT+i,
                        Cinema.INTERPOLATE+current.motionIndex,Cinema.CAPTIONS+caption).withIndex()){
                        val v=boxes.single{it[0]==id}
                        val b=selected[index].first
                        check(b.x>=v[1]&&b.y>=v[2]&&b.r<=v[3]&&b.b<=v[4])
                    }
                }
            }
        }
        file.writeText(lines.joinToString("\n"))
        a.close()
        println("PASS cinema navigation including subtitle modes, exactly one lens per row")
    }

    private fun login(){
        for(test in 0..3){
            val h=TestHost()
            val u=h.ui
            h.requestCode=true
            u.show(false)
            h.tap("profile");h.tap("signIn");h.tap("enlargeQR")
            h.tick()
            check(u.page.status==LoginStatus.SCANNED)
            if(test==0)h.fixture.pendingProfile=2
            if(test==1)h.fixture.offlineProfile=2
            if(test>=2)h.fixture.pendingProfile=3
            h.tick()
            check(u.page.qr==null&&u.page.dialog.isEmpty()&&u.page.waiting)
            if(test==3)u.back()
            repeat(2){h.tick()}
            if(test==2){
                check(!u.page.waiting&&u.page.error.isNotEmpty()&&AuthEvent.VERIFY_FAILED in h.events)
                h.tap("recheck")
            }
            check(h.fixture.qrCalls==1&&u.page.route==PROFILE)
            check((u.member!=null)==(test!=3))
            check((AuthEvent.SIGNED_IN in h.events)==(test!=3))
            h.done()
        }
        println("PASS phone confirmation, delayed account, timeouts, verify again without re-scan, cancel while checking")
    }
    private fun asynchronous() {
        val h=TestHost()
        val u=h.ui
        h.async=true
        u.show(false)
        h.tap("tab:POPULAR")
        val early=h.jobs.removeFirst()
        h.jobs.removeFirst()()
        check(u.page.route==POPULAR && u.page.list.isNotEmpty())
        early()
        check(u.page.route==POPULAR)
        h.tap("card:0")
        check(u.page.waiting)
        u.back();h.jobs.removeFirst()()
        check(u.page.route==POPULAR)
        h.tap("card:1");h.jobs.removeFirst()();h.tap("play3d")
        check(u.resolving)
        h.tap("cancel")
        h.jobs.removeFirst()()
        check(h.last==null && !u.resolving)
        h.tap("search")
        u.type("a");h.tick();u.type("b");h.tick()
        h.jobs.removeLast()();h.jobs.removeFirst()()
        check(u.page.suggestions.first().startsWith("b"))
        u.go(HOME)
        h.fixture.failHome=true
        u.refresh();h.jobs.removeFirst()()
        check(u.page.source=="热门精选")
        h.fixture.unreachable=true
        u.refresh();h.jobs.removeFirst()()
        check(u.page.error.isNotBlank())
        h.tap("local");h.tap("localPlay:0")
        check(h.last?.id=="demo")
        h.tap("tab:HOME")
        h.fixture.unreachable=false
        h.tap("retry")
        h.done();h.jobs.removeFirst()()
        println("PASS stale requests, delayed suggestions, cancellation, fallback, offline files and shutdown")
    }
    private fun checkNonNestedOverlaps(u: Portal, label: String) {
        val targets = u.targets.filter { !it.key.startsWith("save:") }
        for (i in targets.indices) {
            val a = targets[i].box
            for (j in i + 1 until targets.size) {
                val b = targets[j].box
                check(a.x >= b.r || b.x >= a.r || a.y >= b.b || b.y >= a.b) {
                    "Overlapping targets on $label: ${targets[i].key} $a vs ${targets[j].key} $b"
                }
            }
        }
    }

    private fun checkCinemaBoxes(boxes: List<List<Int>>, w: Int, h: Int, label: String, minH: Int = 48) {
        for ((i, t) in boxes.withIndex()) {
            check(t[1] >= 0 && t[2] >= 0 && t[3] <= w && t[4] <= h && t[3] - t[1] >= 48 && t[4] - t[2] >= minH) { "Bad $label hit $t" }
            for (j in 0 until i) {
                val r = boxes[j]
                check(t[1] >= r[3] || r[1] >= t[3] || t[2] >= r[4] || r[2] >= t[4]) { "Overlap $label $t $r" }
            }
        }
    }

    private fun piliPlusAlignmentTests() {
        // (a) Route.PARTITION: official region pills, switching rid=1,4,188, regionRanking toggle, zero hit overlaps.
        run {
            val h = TestHost()
            val u = h.ui
            u.show(false)
            h.tap("tab:PARTITION")
            check(u.page.route == PARTITION && u.page.columns == 4)
            check(u.targets.count { it.key.startsWith("region:") } == BiliCatalog.regions.size) { "Missing official region pills" }
            val regionFirstIds = mutableListOf<Set<String>>()
            for (rid in listOf(1, 4, 188)) {
                h.tap("region:$rid")
                check(u.page.route == PARTITION && u.page.regionId == rid)
                val rName = BiliCatalog.regions.first { it.rid == rid }.name
                check(h.fixture.regionCalls.last() == Triple(rid, 1, false)) { "regionCall mismatch ${h.fixture.regionCalls.last()}" }
                check(u.page.list.isNotEmpty() && u.page.list.all { it.subtitle.startsWith(rName) }) { "Wrong region feed for $rid" }
                regionFirstIds += u.page.list.map { it.id }.toSet()
                checkNonNestedOverlaps(u, "PARTITION rid=$rid")
            }
            check(regionFirstIds[0].intersect(regionFirstIds[1]).isEmpty() &&
                regionFirstIds[1].intersect(regionFirstIds[2]).isEmpty()) { "Region feeds must return distinct videos" }

            h.tap("regionMode:ranking")
            check(u.page.regionRanking && h.fixture.regionCalls.last().third && !u.page.hasNext)
            check(u.page.list.isNotEmpty() && u.page.list.all { it.subtitle.contains("分区排行") })
            checkNonNestedOverlaps(u, "PARTITION ranking")

            h.tap("regionMode:dynamic")
            check(!u.page.regionRanking && !h.fixture.regionCalls.last().third && u.page.hasNext)
            check(u.page.list.isNotEmpty() && u.page.list.all { it.subtitle.contains("分区动态") })
            checkNonNestedOverlaps(u, "PARTITION dynamic")
            h.done()
            println("PASS alignment (a): Route.PARTITION regions, ranking/dynamic toggle, zero hit-box overlaps")
        }

        // (b) Route.POPULAR: all three modes via real pills and setters.
        run {
            val h = TestHost()
            val u = h.ui
            u.show(false)
            h.tap("tab:POPULAR")
            check(u.page.route == POPULAR && u.page.columns == 4)
            val labels = listOf("综合热门", "全站排行", "入站必刷")
            for (mode in 0..2) {
                h.tap("popularMode:$mode")
                check(u.page.route == POPULAR && u.page.popularMode == mode)
                check(h.fixture.popularCalls.last() == (mode to 1)) { "popularCall mismatch ${h.fixture.popularCalls.last()}" }
                check(u.page.list.isNotEmpty() && u.page.list.all { it.subtitle.startsWith(labels[mode]) }) { "Mode label missing for $mode" }
                check(u.page.hasNext == (mode == 0))
                checkNonNestedOverlaps(u, "POPULAR mode=$mode")
            }
            u.setPopularMode(0)
            check(u.page.popularMode == 0 && h.fixture.popularCalls.last().first == 0)
            h.done()
            println("PASS alignment (b): Route.POPULAR 综合热门 / 全站排行 / 入站必刷 modes")
        }

        // (c) Route.LIVE: guest areas, following login prompt vs signed list, card click -> liveStream Tracks.isLive.
        run {
            val h = TestHost()
            val u = h.ui
            h.fixture.signed = false
            u.show(false)
            u.refreshMember()
            check(u.member == null)
            h.tap("tab:LIVE")
            check(u.page.route == LIVE && u.page.list.size == 12 && u.page.list.all { it.isLive })
            check(u.targets.count { it.key.startsWith("liveArea:") } == BiliCatalog.liveAreas.size) { "Missing live area pills" }
            checkNonNestedOverlaps(u, "LIVE recommend guest")
            for (areaId in listOf(0, 2, 6, 9, 13)) {
                h.tap("liveArea:$areaId")
                check(u.page.liveAreaId == areaId)
                val areaName = BiliCatalog.liveAreas.first { it.id == areaId }.name
                check(h.fixture.liveCalls.last() == Triple(areaId, 1, false))
                check(u.page.list.size == 12 && u.page.list.all { it.isLive && it.subtitle == areaName && it.roomId in 10000L..10011L })
                checkNonNestedOverlaps(u, "LIVE area=$areaId")
            }
            val liveCallsBeforeGuestFollow = h.fixture.liveCalls.size
            h.tap("liveTab:1")
            check(u.page.liveTab == 1 && u.page.list.isEmpty())
            check(u.targets.any { it.key == "liveSignIn" }) { "Guest following tab must show login prompt" }
            check(h.fixture.liveCalls.size == liveCallsBeforeGuestFollow) { "Guest following tab should not fetch live feed" }
            checkNonNestedOverlaps(u, "LIVE following guest prompt")

            h.fixture.signed = true
            u.refreshMember()
            check(u.member != null)
            u.refresh()
            check(u.page.list.size == 12 && u.page.list.all { it.isLive })
            check(h.fixture.liveCalls.last().third) { "Signed following tab must query following live feed" }
            checkNonNestedOverlaps(u, "LIVE following signed")

            h.tap("liveTab:0")
            check(u.page.liveTab == 0 && u.page.list.size == 12)
            h.fixture.liveStreamCalls.clear()
            h.tap("card:0")
            check(h.fixture.liveStreamCalls.isNotEmpty()) { "Clicking live card did not invoke liveStream" }
            check(h.fixture.liveStreamCalls.last().first == 10000L)
            check(h.lastTracks?.isLive == true && h.last?.isLive == true && h.last?.roomId == 10000L) { "Live playback did not start isLive Tracks" }
            u.closeTheater()
            h.done()
            println("PASS alignment (c): Route.LIVE areas, guest/signed following, live card -> liveStream isLive")
        }

        // (d) Home refresh strictly increments Request.refreshIdx: 0 -> 1 -> 2 (and via 换一批 target).
        run {
            val h = TestHost()
            val u = h.ui
            u.show(false)
            check(u.page.route == HOME)
            check(h.fixture.queries.last { it.route == HOME }.refreshIdx == 0)
            u.refresh()
            check(h.fixture.queries.last { it.route == HOME }.refreshIdx == 1)
            h.tap("refresh")
            check(h.fixture.queries.last { it.route == HOME }.refreshIdx == 2)
            u.refresh()
            check(h.fixture.queries.filter { it.route == HOME }.map { it.refreshIdx } == listOf(0, 1, 2, 3)) {
                "refreshIdx sequence wrong: ${h.fixture.queries.filter { it.route == HOME }.map { it.refreshIdx }}"
            }
            h.done()
            println("PASS alignment (d): Home 换一批 refreshIdx strictly increments 0 -> 1 -> 2 -> 3")
        }

        danmakuAlignmentTests()
        liveJsonAlignmentTests()
        shelfCinemaNextAlignmentTests()
    }

    private fun danmakuAlignmentTests() {
        fun varint(v: Long): ByteArray {
            val out = ArrayList<Byte>()
            var x = v
            while (true) {
                val b = (x and 0x7F).toInt()
                x = x ushr 7
                if (x != 0L) out.add((b or 0x80).toByte()) else { out.add(b.toByte()); break }
            }
            return out.toByteArray()
        }
        fun tag(field: Int, wire: Int) = varint(((field shl 3) or wire).toLong())
        fun ld(field: Int, payload: ByteArray): ByteArray = tag(field, 2) + varint(payload.size.toLong()) + payload
        fun concat(vararg parts: ByteArray): ByteArray {
            val out = java.io.ByteArrayOutputStream()
            for (p in parts) out.write(p)
            return out.toByteArray()
        }
        fun deflate(data: ByteArray, nowrap: Boolean = false): ByteArray {
            val bos = java.io.ByteArrayOutputStream()
            val d = java.util.zip.Deflater(java.util.zip.Deflater.DEFAULT_COMPRESSION, nowrap)
            val dos = java.util.zip.DeflaterOutputStream(bos, d)
            dos.write(data); dos.finish(); dos.close()
            return bos.toByteArray()
        }

        // Hand-encoded protobuf DmSegMobileReply (field 1 repeated DmElem, elem text field 7).
        fun elem(id: Long, prog: Long, mode: Long, fs: Long, color: Long, text: String): ByteArray =
            concat(tag(1, 0) + varint(id), tag(2, 0) + varint(prog), tag(3, 0) + varint(mode),
                tag(4, 0) + varint(fs), tag(5, 0) + varint(color), tag(6, 0) + varint(7),
                ld(6, byteArrayOf(1, 2, 3)), ld(7, text.toByteArray(Charsets.UTF_8)))
        val seg = concat(
            ld(1, elem(11L, 2500L, 1L, 25L, 16711680L, "第三条")),
            ld(1, elem(10L, 1000L, 5L, 28L, 65280L, "第一条 高能")),
            ld(1, elem(12L, 1800L, 4L, 24L, 16777215L, "第二条 底部")),
            ld(1, elem(13L, 900L, 9L, 25L, 0xFFFFFFL, "非法模式应过滤")),
            ld(1, elem(14L, 800L, 1L, 25L, 0xFFFFFFL, "   ")),
            ld(1, elem(15L, 3000L, 1L, 25L, 0xFFFFFFL, "长".repeat(100)))
        )
        val parsed = DanmakuParser.parseSegSo(seg)
        check(parsed.map { it.text }.take(3) == listOf("第一条 高能", "第二条 底部", "第三条")) { "seg texts $parsed" }
        check(parsed[0].timeMs == 1000L && parsed[0].color == 0xFF00 && parsed[0].mode == 5 && parsed[0].id == 10L)
        check(parsed[1].color == 0xFFFFFF && parsed[1].mode == 4)
        check(parsed.last().text.length == 80 && parsed.none { it.text.contains("非法") }) { "mode filter or 80-char cap failed" }

        // XML list in zlib deflate, raw deflate, and plain UTF-8; entities + mode filter + sort.
        val xml = """<?xml version="1.0" encoding="UTF-8"?><i><chatserver>chat.bilibili.com</chatserver>
            <d p="12.34,1,25,16777215,1700000000,0,abc,0,1">前排 &amp; &lt;高能&gt;</d>
            <d p="1.5,5,28,16711680,1700000000,0,abc,0,2">顶部弹幕</d>
            <d p="3.0,7,25,16777215,1700000000,0,abc,0,3">非法模式</d>
            <d p="4.0,1,25,16777215,1700000000,0,abc,0,4">   </d></i>""".toByteArray(Charsets.UTF_8)
        for (bytes in listOf(deflate(xml), deflate(xml, nowrap = true), xml)) {
            val list = DanmakuParser.parseListXml(bytes)
            check(list.size == 2)
            check(list[0].text == "顶部弹幕" && list[0].timeMs == 1500L && list[0].mode == 5 && list[0].color == 0xFF0000)
            check(list[1].text == "前排 & <高能>" && list[1].timeMs == 12340L)
        }

        // DanmakuEngine track allocation, fixed lanes, live push, enable toggle, reset.
        val eng = DanmakuEngine()
        eng.loadSegment(0, listOf(
            DanmakuItem(1000, "同轨测试甲", 1, 0xFFFFFF),
            DanmakuItem(1000, "同轨测试乙", 1, 0xFFFFFF),
            DanmakuItem(1200, "顶部固定", 5, 0xFFE066)
        ))
        check(eng.hasSegment(0))
        val cfg = DanmakuConfig(enabled = true, area = 0.5f, fontScale = 1.0f, alpha = 0.85f, speed = 1.0f)
        val a1 = eng.step(1300L, 1280, 720, cfg)
        check(a1.size == 3 && a1.map { it.y }.toSet().size == 3) { "Engine must place simultaneous items on distinct tracks: $a1" }
        eng.pushLive(DanmakuItem(0L, "实时直播弹幕", 1, 0x66D9E8), 2000L)
        val a2 = eng.step(2100L, 1280, 720, cfg)
        check(a2.any { it.item.text == "实时直播弹幕" })
        check(eng.step(2200L, 1280, 720, cfg.copy(enabled = false)).isEmpty())
        eng.reset()
        check(eng.step(2300L, 1280, 720, cfg).isEmpty())

        // LiveDanmakuClient raw protobuf=1 multi-packet frames + zlib protoVer=2 frames + control packets.
        val j1 = org.json.JSONObject().put("cmd", "DANMU_MSG").put("info",
            org.json.JSONArray().put(org.json.JSONArray().put(0).put(1).put(25).put(16711680)).put("第一条弹幕"))
        val j2 = org.json.JSONObject().put("cmd", "DANMU_MSG").put("info",
            org.json.JSONArray().put(org.json.JSONArray().put(0).put(4).put(28).put(65535)).put("底部弹幕"))
        val other = org.json.JSONObject().put("cmd", "INTERACT_WORD").toString().toByteArray(Charsets.UTF_8)
        val raw = concat(
            LiveDanmakuClient.encodePacket(5, j1.toString().toByteArray(Charsets.UTF_8), protoVer = 1),
            LiveDanmakuClient.encodePacket(3, byteArrayOf(1, 2, 3, 4), protoVer = 1),
            LiveDanmakuClient.encodePacket(5, other, protoVer = 0),
            LiveDanmakuClient.encodePacket(5, j2.toString().toByteArray(Charsets.UTF_8), protoVer = 1)
        )
        val decoded = LiveDanmakuClient.decodePackets(raw, nowMs = 777_000L)
        check(decoded.map { it.text } == listOf("第一条弹幕", "底部弹幕")) { "raw packet decode failed: $decoded" }
        check(decoded[0].color == 16711680 && decoded[1].mode == 4 && decoded[0].timeMs == 777_000L)

        val inner = concat(
            LiveDanmakuClient.encodePacket(5, j1.toString().toByteArray(Charsets.UTF_8), protoVer = 0),
            LiveDanmakuClient.encodePacket(5, j2.toString().toByteArray(Charsets.UTF_8), protoVer = 0)
        )
        val outer = LiveDanmakuClient.encodePacket(5, deflate(inner), protoVer = 2) +
            LiveDanmakuClient.encodePacket(2, byteArrayOf(0, 0, 0, 1), protoVer = 1)
        val d2 = LiveDanmakuClient.decodePackets(outer, nowMs = 888_000L)
        check(d2.map { it.text } == listOf("第一条弹幕", "底部弹幕") && d2.all { it.timeMs == 888_000L }) { "zlib protoVer=2 decode failed: $d2" }
        println("PASS alignment (e): DanmakuParser seg.so/XML, DanmakuEngine tracks & live push, LiveDanmakuClient raw/zlib packets")
    }

    private fun liveJsonAlignmentTests() {
        val room = Bili.liveRoom(org.json.JSONObject("""{"room_id":22420000,"title":"  深夜  <em>歌回</em>  ","uname":"测试主播","cover":"//i0.hdslb.com/bfs/live/cover.jpg","online":54321,"area_name":"娱乐","live_status":1}"""))!!
        check(room.id == "live:22420000" && room.roomId == 22420000L && room.isLive && room.views == 54321L)
        check(room.title == "深夜 歌回" && room.creator == "测试主播" && room.subtitle == "娱乐" && room.poster.startsWith("https://"))
        check(Bili.liveRoom(org.json.JSONObject("""{"roomid":333,"title":"roomid fallback","areaname":"网游","online":10}"""))!!.roomId == 333L)
        check(Bili.liveRoom(org.json.JSONObject("""{"room_id":123,"title":"未开播","live_status":0}""")) == null)
        check(Bili.liveRoom(org.json.JSONObject("""{"room_id":0,"title":"无房间"}""")) == null)

        fun codecObj(name: String, base: String, qn: Int, hosts: List<String>): org.json.JSONObject {
            val arr = org.json.JSONArray()
            for (h in hosts) arr.put(org.json.JSONObject().put("host", h).put("extra", "?exp=123"))
            return org.json.JSONObject().put("codec_name", name).put("base_url", base).put("current_qn", qn).put("qn", qn).put("url_info", arr)
        }
        fun streamObj(proto: String, fmt: String, codecs: List<org.json.JSONObject>) = org.json.JSONObject().put("protocol_name", proto)
            .put("format", org.json.JSONArray().put(org.json.JSONObject().put("format_name", fmt).put("codec", org.json.JSONArray().apply { codecs.forEach { put(it) } })))
        val flv = streamObj("http_stream", "flv", listOf(codecObj("avc", "/live/flv.flv", 10000, listOf("https://flv.bilivideo.com"))))
        val hlsTs = streamObj("http_hls", "ts", listOf(codecObj("avc", "/live/ts.m3u8", 10000, listOf("https://ts.bilivideo.com"))))
        val hlsFmp4 = streamObj("http_hls", "fmp4", listOf(
            codecObj("hevc", "/live/hevc.m3u8", 10000, listOf("https://hevc.bilivideo.com")),
            codecObj("avc", "/live/avc.m3u8", 10000, listOf("https://primary.bilivideo.com", "https://backup.bilivideo.com", "https://third.bilivideo.com"))))
        val lt = Bili.liveTracks(org.json.JSONObject().put("playurl_info", org.json.JSONObject().put("playurl",
            org.json.JSONObject().put("stream", org.json.JSONArray().put(flv).put(hlsTs).put(hlsFmp4)))))
        check(lt.isLive && lt.video == "https://primary.bilivideo.com/live/avc.m3u8?exp=123") { "HLS fmp4 avc not preferred over ts/FLV/hevc: ${lt.video}" }
        check(!lt.isDash && lt.retrySeek() === lt && lt.fallback()?.let { it.isLive && !it.isDash && it.video == lt.backupVideo } == true)
        check(lt.backupVideo == "https://backup.bilivideo.com/live/avc.m3u8?exp=123") { "Live backup URL not preserved: ${lt.backupVideo}" }
        check(lt.codec == "avc" && lt.quality == 10000 && lt.width == 1920 && lt.height == 1080 && lt.audio.isEmpty())
        val officialHost = lt.video.substringBefore("/live/")
        val pcdnHost = officialHost.replace("primary.", "edge.mcdn.") + ":4483"
        val hlsPcdnFirst = streamObj("http_hls", "fmp4", listOf(
            codecObj("avc", "/live/avc.m3u8", 10000, listOf(pcdnHost, officialHost))))
        val ltRanked = Bili.liveTracks(org.json.JSONObject().put("playurl_info", org.json.JSONObject().put("playurl",
            org.json.JSONObject().put("stream", org.json.JSONArray().put(hlsPcdnFirst)))))
        check(ltRanked.video.startsWith(officialHost) && ltRanked.backupVideo.startsWith(pcdnHost)) {
            "liveTracks must demote PCDN/non-443 host below official 443 CDN: ${ltRanked.video} / ${ltRanked.backupVideo}"
        }
        println("PASS alignment (f): Bili.liveRoom & Bili.liveTracks HLS-over-FLV, PCDN demotion, backup URL, isLive")
    }

    private fun shelfCinemaNextAlignmentTests() {
        // Shelf persistence + invalid value rejection.
        val mem = Memory()
        val s1 = Shelf(mem)
        s1.setPlaybackRate(1.5f); s1.setAutoNext(false); s1.setDanmakuEnabled(false)
        s1.setDanmakuArea(0.75f); s1.setDanmakuFontScale(1.25f); s1.setDanmakuAlpha(0.5f); s1.setDanmakuSpeed(1.25f)
        s1.setPlaybackRate(0.33f)
        s1.setDanmakuArea(0.33f)
        s1.record(Video("BV1PERSIST01", "历史持久化测试", "UP", duration = 300, cid = 777L, aid = 888999L), 42_000L, 300_000L, false)
        s1.toggle(Video("live:22420000", "直播收藏测试", "主播", isLive = true, roomId = 22420000L), bookmark = true)
        val s2 = Shelf(mem)
        check(s2.playbackRate == 1.5f && !s2.autoNext && !s2.danmakuEnabled && s2.danmakuArea == 0.75f &&
            s2.danmakuFontScale == 1.25f && s2.danmakuAlpha == 0.5f && s2.danmakuSpeed == 1.25f) { "Shelf persistence failed" }
        val restoredVod = s2.history.first { it.id == "BV1PERSIST01" }
        val restoredLive = s2.saved.first { it.id == "live:22420000" }
        check(restoredVod.aid == 888999L && !restoredVod.isLive) { "Shelf lost aid on restore: $restoredVod" }
        check(restoredLive.isLive && restoredLive.roomId == 22420000L) { "Shelf lost live/roomId on restore: $restoredLive" }

        // Portal setters -> Shelf + host act sync + danmakuConfig().
        val h = TestHost()
        val u = h.ui
        u.show(false)
        u.setPlaybackRate(1.5f)
        check(u.shelf.playbackRate == 1.5f && h.option.playbackRate == 1.5f)
        u.setAutoNext(false)
        check(!u.shelf.autoNext && !h.option.autoNext)
        u.setDanmakuEnabled(false)
        check(!u.shelf.danmakuEnabled && !h.option.danmakuEnabled)
        u.setDanmakuArea(0.75f)
        check(u.shelf.danmakuArea == 0.75f && h.option.danmakuArea == 0.75f)
        u.setDanmakuFontScale(1.25f)
        check(u.shelf.danmakuFontScale == 1.25f && h.option.danmakuFontScale == 1.25f)
        u.setDanmakuAlpha(0.5f)
        check(u.shelf.danmakuAlpha == 0.5f && h.option.danmakuAlpha == 0.5f)
        u.setDanmakuSpeed(1.25f)
        check(u.shelf.danmakuSpeed == 1.25f && h.option.danmakuSpeed == 1.25f)
        check(u.danmakuConfig() == DanmakuConfig(false, 0.75f, 1.25f, 0.5f, 1.25f))
        h.act(Action.PLAYBACK_RATE, 125)
        check(h.option.playbackRate == 1.25f)
        h.act(Action.AUTO_NEXT, 1)
        check(h.option.autoNext)
        u.setDanmakuEnabled(true)
        check(h.option.danmakuEnabled)
        val persisted = Shelf(h.memory)
        check(persisted.playbackRate == 1.5f && !persisted.autoNext && persisted.danmakuArea == 0.75f && persisted.danmakuSpeed == 1.25f)

        // Cinema.drawDock: DOCK_DANMAKU present; live hides SEEK.
        val baseState = NowPlaying("测试片", 12000, 60000, false, false, false, "", 518, 2, 0, 2400, 90, 1920, 1080, false,
            playbackRate = 1.25f, danmakuEnabled = true, danmakuArea = 0.5f, isLive = false)
        val (vImg, vRaw) = h.paintDock(baseState, 1536)
        val vBoxes = vRaw.toList().chunked(5)
        val vIds = vBoxes.map { it[0] }.toSet()
        check(Cinema.DOCK_DANMAKU in vIds && Cinema.SEEK in vIds)
        checkCinemaBoxes(vBoxes, 1536, 640, "dockVod")
        vImg.flush()

        val (localImg, localTargets) = h.paintDock(baseState.copy(localDecoder = true, softwareDecoder = true,
            message = "软解 片源 25.0 · 到帧 25.0 · 生成 25.0 · 提交 25.0 FPS · 屏幕 90 Hz"), 1536)
        val localButtons = localTargets.toList().chunked(5)
        check(localButtons.any { it[0] == Cinema.DOCK_DECODER } && localButtons.none { it[0] == Cinema.DOCK_DANMAKU })
        check(Cinema.navigate(false, Cinema.FLAT, 7, 0, true, true) == Cinema.DOCK_DECODER)
        check(Cinema.navigate(false, Cinema.FLAT, 7, 0, true) == Cinema.DOCK_DANMAKU)
        checkCinemaBoxes(localButtons, 1536, 640, "dockLocal")
        localImg.flush()

        val (lImg, lRaw) = h.paintDock(baseState.copy(isLive = true), 1536)
        val lBoxes = lRaw.toList().chunked(5)
        val lIds = lBoxes.map { it[0] }.toSet()
        check(Cinema.DOCK_DANMAKU in lIds && Cinema.SEEK !in lIds) { "Live dock must show danmaku and hide SEEK: $lIds" }
        checkCinemaBoxes(lBoxes, 1536, 640, "dockLive")
        lImg.flush()

        // Cinema.drawSideSettings: PLAYBACK_RATE_BASE, DANMAKU_AREA_BASE and quality enhancement pills rendered.
        val (sImg, sRaw) = h.paintSideSettings(baseState, 420)
        val sBoxes = sRaw.toList().chunked(5)
        val sIds = sBoxes.map { it[0] }.toSet()
        check((0..4).all { Cinema.PLAYBACK_RATE_BASE + it in sIds }) { "Missing playback rate pills" }
        check((0..3).all { Cinema.DANMAKU_AREA_BASE + it in sIds }) { "Missing danmaku area pills" }
        check(Cinema.LDI_MODE in sIds && Cinema.CONTENT_PRESET in sIds && Cinema.HUD_MASK in sIds) {
            "Missing LDI_MODE / CONTENT_PRESET / HUD_MASK pills"
        }
        for (id in listOf(Cinema.LDI_MODE, Cinema.CONTENT_PRESET, Cinema.HUD_MASK)) {
            val b = sBoxes.first { it[0] == id }
            check(b[4] - b[2] >= 40) { "Quality enhancement pill height below 40: $b" }
        }
        checkCinemaBoxes(sBoxes, 420, 820, "sideSettings", minH = 40)
        run {
            val start = Cinema.navigate(true, 0, 0, 2, true)
            val queue = java.util.ArrayDeque<Int>().apply { add(start) }
            val seen = mutableSetOf(start)
            while (queue.isNotEmpty()) {
                val id = queue.removeFirst()
                for (key in 6..9) {
                    val next = Cinema.navigate(true, id, key, 2, true)
                    if (seen.add(next)) queue.add(next)
                }
            }
            check(Cinema.NIGHT_MODE in seen && Cinema.LDI_MODE in seen && Cinema.CONTENT_PRESET in seen && Cinema.HUD_MASK in seen) {
                "Theater side-settings navigation must reach the theme and quality controls: $seen"
            }
        }
        sImg.flush()

        // playNextInTheater auto-advances queue to next item (local and web tracks).
        val localQ = (1..4).map { Video("content://local/auto/$it", "自动连播第 $it 集", "本地片库", duration = 600, cid = it.toLong()) }
        u.openTheater(localQ[0], localQ, false)
        check(u.theater.currentId == localQ[0].id && h.last?.id == localQ[0].id)
        check(u.playNextInTheater())
        check(u.theater.currentId == localQ[1].id && h.last?.id == localQ[1].id) { "playNextInTheater did not advance queue" }
        u.closeTheater()

        val webQ = listOf(h.fixture.video(1), h.fixture.video(2), h.fixture.video(3))
        u.openTheater(webQ[0], webQ, false)
        check(h.last?.id == webQ[0].id)
        check(u.playNextInTheater())
        check(u.theater.currentId == webQ[1].id && h.last?.id == webQ[1].id) { "Web queue playNextInTheater failed" }
        u.closeTheater()

        // Fixture like / cloud later / history report overrides hooked into Portal.
        h.fixture.signed = true
        u.refreshMember()
        check(u.member != null)
        u.go(HOME)
        val target = h.fixture.video(5)
        h.fixture.likedAids.add(target.aid)
        u.detail(target)
        check(u.page.route == DETAIL && u.page.liked) { "loadDetail must sync initial hasLiked state" }
        u.likeCurrentDetail()
        check(h.fixture.likeCalls.isNotEmpty() && h.fixture.likeCalls.last() == (target.aid to false) && !u.page.liked) { "toggleLike cancel failed: ${h.fixture.likeCalls}" }
        u.likeCurrentDetail()
        check(h.fixture.likeCalls.last() == (target.aid to true) && u.page.liked) { "toggleLike re-like failed: ${h.fixture.likeCalls}" }
        u.addCurrentToCloudLater()
        check(target.id in h.fixture.cloudLaterCalls) { "addCloudLater not called" }
        u.addCurrentToCloudLater()
        check(target.aid in h.fixture.cloudLaterRemoves) { "removeCloudLater(aid) not called on toggle-off" }
        h.fixture.failCloudLater = true
        u.addCurrentToCloudLater()
        check(u.shelf.later.none { it.id == target.id })
        check(u.message == "云端稍后看同步失败") { "Cloud later failure hint missing: ${u.message}" }
        h.fixture.failCloudLater = false
        u.reportCloudHistory(target, 45_000L)
        check(h.fixture.historyReports.contains(Triple(target.aid, target.cid, 45L))) { "reportHistory not called: ${h.fixture.historyReports}" }

        // Theater play failure rolls back native dual-pane state cleanly.
        val failTarget = h.fixture.video(6)
        h.fixture.unreachable = true
        u.openTheater(failTarget, listOf(failTarget), false)
        check(!u.theater.active && h.action == Action.TOGGLE_DUAL && !h.option.dualPane) {
            "Failed theater start did not roll back dual-pane state: active=${u.theater.active}, action=${h.action}, dualPane=${h.option.dualPane}"
        }
        h.fixture.unreachable = false

        // Cancelling an in-flight openTheater() via back() emits TOGGLE_DUAL=0.
        run {
            val hc = TestHost()
            val uc = hc.ui
            hc.async = true
            uc.show(false)
            val v = hc.fixture.video(7)
            uc.openTheater(v, listOf(v), true)
            check(uc.theater.active && uc.resolving && hc.option.dualPane)
            uc.back()
            check(!uc.theater.active && !uc.resolving && hc.action == Action.TOGGLE_DUAL && !hc.option.dualPane) {
                "back() cancel during openTheater did not emit TOGGLE_DUAL=0: active=${uc.theater.active}, dualPane=${hc.option.dualPane}"
            }
            hc.done()
        }

        // Async loadDetail hasLiked must not overwrite a concurrent likeCurrentDetail().
        run {
            val hl = TestHost()
            val ul = hl.ui
            hl.fixture.signed = true
            ul.show(false)
            ul.refreshMember()
            val v = hl.fixture.video(8)
            hl.fixture.likedAids.clear()
            hl.async = true
            ul.detail(v)
            check(hl.jobs.size == 1) { "Expected detail job queued, got ${hl.jobs.size}" }
            hl.jobs.removeFirst()() // completes api.detail() and queues api.hasLiked()
            check(hl.jobs.size == 1 && !ul.page.liked) { "Expected hasLiked job queued" }
            val staleHasLiked = hl.jobs.removeFirst()
            ul.likeCurrentDetail() // increments likeSeq and queues toggleLike(true)
            check(hl.jobs.size == 1)
            hl.jobs.removeFirst()() // completes toggleLike(true) -> p.liked = true
            check(ul.page.liked) { "toggleLike did not set liked=true" }
            hl.fixture.likedAids.clear()
            staleHasLiked() // late hasLiked(false) must be ignored
            check(ul.page.liked) { "Stale hasLiked overwrote concurrent likeCurrentDetail()" }
            hl.done()
        }

        // Shelf.progress() backfills aid and preserves non-empty video.subtitle when past.subtitle is empty.
        run {
            val sm = Shelf(Memory())
            val past = Video("BV1PROGRESS1", "进度回填测试", "UP", duration = 600, cid = 555L, aid = 777888L, subtitle = "")
            sm.record(past, 90_000L, 600_000L, false)
            val fresh = Video("BV1PROGRESS1", "进度回填测试", "UP", duration = 600, cid = 555L, aid = 0L, subtitle = "P1 序章")
            val merged = sm.progress(fresh)
            check(merged.aid == 777888L && merged.subtitle == "P1 序章" && merged.position == 90L) {
                "Shelf.progress did not backfill aid or preserve subtitle: $merged"
            }
        }

        h.done()
        println("PASS alignment (g): Shelf & Portal settings persistence, dock/side-settings IDs, playNextInTheater, like/cloud/history")
    }

    private fun data() {
        val raw=JSONObject("""{"bvid":"BV1GJ411x7h7","title":"a <em>海洋</em> &amp; b","duration":"1:02:03",
            "author":"甲","pic":"//i0.hdslb.com/x.jpg","play":222}""")
        val v=checkNotNull(Bili.video(raw))
        check(v.duration==3723L && v.title=="a 海洋 & b" && v.poster.startsWith("https://"))
        check(Web.poster("https://hdslb.com.invalid/pic").isEmpty())
        check(Web.scan("https://example.invalid/").isEmpty())
        for(host in listOf("passport.bilibili.com","account.bilibili.com")){
            check(Web.scan("https://$host/scan").isNotEmpty())
            for(url in listOf("https://$host.invalid/","https://$host@other.invalid/","http://$host/",
                "https://$host:8080/","https://other.$host/")) check(Web.scan(url).isEmpty())
        }
        check(Web.media("file:///sdcard/test.mp4").isEmpty())
        check(Web.media("https://x.bilivideo.com@other.invalid/").isEmpty())
        val d=JSONObject("""{"dash":{"video":[
            {"id":80,"base_url":"https://test.bilivideo.com/high","codecs":"hev1"},
            {"id":32,"baseUrl":"https://test.bilivideo.com/av1","codecs":"av01"},
            {"id":32,"baseUrl":"https://example.invalid/unsupported","backup_url":["https://test.bilivideo.com/low","https://test.bilivideo.com/reserve"],"codecs":"avc1"}],
            "audio":[{"bandwidth":5,"base_url":"https://test.bilivideo.com/a"},
            {"bandwidth":80,"base_url":"https://test.bilivideo.com/b"}]}}""")
        val t=Bili.tracks(d,64)
        check(t.codec=="avc1" && t.video.endsWith("low") && t.audio.endsWith("/b") && t.backupVideo.endsWith("reserve"))
        check(t.isDash && !t.isLive)
        val backup = checkNotNull(t.fallback())
        check(backup.isDash && !backup.isLive && backup.audio == t.audio && backup.video == t.backupVideo)
        check(backup.fallback() == null && t.fallbackAudio() == null)
        val separate = Bili.tracks(JSONObject(d.toString()).apply {
            getJSONObject("dash").getJSONArray("audio").getJSONObject(1)
                .put("backupUrl", org.json.JSONArray().put("https://test.bilivideo.com/other-audio"))
        }, 64)
        val alternate = separate.retrySeek()
        check(alternate.isDash && alternate.video == separate.backupVideo && alternate.audio == separate.backupAudio)
        val primary = checkNotNull(alternate.fallback())
        check(primary.video == separate.video && primary.audio == separate.audio && primary.fallback() == null)
        check(primary.retrySeek() === primary && t.retrySeek().backupAudio.isEmpty())
        val audioOnly = checkNotNull(separate.fallbackAudio())
        check(audioOnly.video == t.video && audioOnly.audio == separate.backupAudio && audioOnly.isDash)
        check(audioOnly.backupVideo == t.backupVideo && audioOnly.fallbackAudio() == null)
        check(audioOnly.fallback()?.let { it.video == t.backupVideo && it.audio == audioOnly.audio } == true)
        val silent = Bili.tracks(JSONObject(d.toString()).apply { getJSONObject("dash").remove("audio") }, 80)
        check(silent.isDash && silent.audio.isEmpty() && silent.fallbackAudio() == null)
        val muxed = Bili.tracks(JSONObject("""{"durl":[{"url":"https://test.bilivideo.com/film.mp4"}]}"""), 80)
        check(!muxed.isDash && !muxed.isLive && muxed.fallback() == null)
        check(Bili.tracks(d,80).quality==80)
        val d4k=JSONObject("""{"dash":{"video":[
            {"id":120,"base_url":"https://test.bilivideo.com/4k-hevc","codecs":"hev1.1.6.L150"},
            {"id":120,"base_url":"https://test.bilivideo.com/4k-avc","codecs":"avc1.640033"},
            {"id":80,"base_url":"https://test.bilivideo.com/1080-avc","codecs":"avc1.640028"}],
            "audio":[{"bandwidth":90,"base_url":"https://test.bilivideo.com/a"}]}}""")
        val t4k=Bili.tracks(d4k,120)
        check(t4k.quality==120 && t4k.codec=="hev1" && t4k.video.endsWith("4k-hevc"))
        check(runCatching {Bili.tracks(JSONObject("""{"dash":{"video":[]}}"""),80)}.exceptionOrNull() is Problem)
        println("PASS guest payload parsing, quality and codec choice (incl. 4K HEVC), scoped HTTPS sources, clean failure")
    }
}

/** Separate JVM entry point so its URLStreamHandlerFactory never conflicts with LoginFlowTest. */
object BiliStreamProbe {
    private val queries = mutableListOf<Map<String, String>>()

    private class Conn(url: java.net.URL) : javax.net.ssl.HttpsURLConnection(url) {
        override fun connect() {}
        override fun usingProxy() = false
        override fun disconnect() {}
        override fun getCipherSuite() = ""
        override fun getLocalCertificates(): Array<java.security.cert.Certificate>? = null
        override fun getServerCertificates(): Array<java.security.cert.Certificate>? = null
        override fun getResponseCode() = 200
        override fun getContentEncoding() = "identity"
        override fun getHeaderFields(): Map<String, List<String>> = emptyMap()
        override fun getInputStream(): java.io.ByteArrayInputStream {
            val body = when (url.path) {
                "/x/web-interface/nav" -> """{"code":0,"data":{"wbi_img":{"img_url":"https://i0.hdslb.com/bfs/wbi/7cd084941338484aae1ad94275c5d327.png","sub_url":"https://i0.hdslb.com/bfs/wbi/4932caff0ff746eab6042ad532821b72.png"}}}"""
                "/x/player/wbi/playurl" -> {
                    val params = (url.query ?: "").split('&').filter { it.isNotEmpty() }.associate {
                        val k = it.substringBefore('=')
                        val v = it.substringAfter('=', "")
                        java.net.URLDecoder.decode(k, "UTF-8") to java.net.URLDecoder.decode(v, "UTF-8")
                    }
                    queries.add(params)
                    """{"code":0,"data":{"dash":{"video":[{"id":116,"base_url":"https://test.bilivideo.com/v116","codecs":"avc1.640033"},{"id":80,"base_url":"https://test.bilivideo.com/v80","codecs":"avc1.640028"}],"audio":[{"bandwidth":80,"base_url":"https://test.bilivideo.com/a"}]}}}"""
                }
                else -> error("Unexpected probe request path ${url.path}")
            }
            return java.io.ByteArrayInputStream(body.toByteArray(Charsets.UTF_8))
        }
    }

    @JvmStatic fun main(args: Array<String>) {
        java.net.URL.setURLStreamHandlerFactory { protocol ->
            if (protocol != "https") null else object : java.net.URLStreamHandler() {
                override fun openConnection(u: java.net.URL) = Conn(u)
            }
        }
        val api = Bili(BiliHttp())
        val auto = api.stream("BV1GJ411x7h7", 12345L, 0)
        val autoParams = queries.last()
        check(autoParams["fourk"] == "1") { "Auto stream must request 4K candidates: $autoParams" }
        check(auto.quality != 80) { "Auto stream track capped at 80: $autoParams" }
        val explicit = api.stream("BV1GJ411x7h7", 12345L, 80)
        check(queries.last()["qn"] == "80" && explicit.quality == 80) { "Explicit 80 stream wrong: ${queries.last()}" }
        println("BiliStreamProbe OK auto qn=${autoParams["qn"]} track=${auto.quality}")
    }
}
