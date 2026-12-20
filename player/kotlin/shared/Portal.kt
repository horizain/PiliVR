package dev.pilivr.zipplayer

import dev.pilivr.zipplayer.Route.*
import java.util.Locale

data class Options(val depth: Int = 384, val level: Int = 2, val eye: Int = 2400, val width: Int = 52,
                   val distance: Int = 31, val hz: Int = 0, val baseline: Int = 0, val current: String = "",
                   val audio: Boolean = false, val interpolate: Boolean = false, val spaceDepth: Int = 100)
enum class Action { PICK, PICK_FOLDER, KEYBOARD, DISPLAY, IPD, QUALITY, LEVEL, CENTER, RESUME, AUDIO, RESTART, EXIT, CLEAR_HISTORY, INTERPOLATE, SPACE_DEPTH }

interface PortalHost {
    fun refreshImages() {}
    fun autoCode(): Boolean = false
    fun auth(event:AuthEvent,code:Int=0) {}
    fun redraw()
    fun options(): Options
    fun files(): List<Video>
    fun act(action: Action, value: Int = 0)
    fun start(item: Video, tracks: Tracks?, stereo: Boolean, startMs: Long)
    fun background(task: () -> Unit)
    fun later(ms: Long, task: () -> Unit)
}

/** A page remains live while a detail page is on top, preserving results, selection and scroll position. */
class Page(val route: Route, var query: String = "", var seed: Video? = null) {
    val list = mutableListOf<Video>()
    var meta: Info? = null
    var part = 0
    var number = 0
    // -1 preserves the explicit next/previous page view until manual scrolling.
    var scrollY=-1
    var introLines=0
    val columns get()=when(route){LOCAL,COMMENTS,INTRO->1;PARTS,FOLDERS->2;else->3}
    val pitch get()=when(route){LOCAL->150;COMMENTS->207;INTRO->48;PARTS->153;FOLDERS->152;HOME->308;else->318}
    val top get()=when(route){HOME->155;INTRO->240;else->207}
    val bottom get()=if(route==INTRO)1080 else 1130
    fun limit(total:Int):Int {
        val rows=(total+columns-1)/columns
        return when(route){
            HOME->((rows-1)*pitch).coerceAtLeast(0)
            INTRO->((rows-11)*pitch).coerceAtLeast(0)
            else->((rows-step/columns)*pitch).coerceAtLeast(0)
        }
    }
    // Upstream pages are not always a multiple of the visible grid (e.g. 17 results
    // after filtering). Keep the start of each visited screen instead of skipping rows.
    val offsets=mutableListOf(0)
    val offset get()=offsets.getOrNull(number) ?: number*step
    val end get()=offsets.getOrNull(number+1) ?: (offset+step)
    fun advance(next:Int) {
        if(offsets.size==number+1) offsets.add(next)
        number++
    }
    fun <T> visible(items:List<T>)=items.drop(offset).take((end-offset).coerceIn(0,step))
    var batch = 0
    var cursor = ""
    var hasNext = false
    var error = ""
    var source = ""
    var title = ""
    var waiting = false
    var request = 0
    var focus = ""
    var suggestions = emptyList<String>()
    var replies = listOf<Reply>()
    var folders = listOf<Group>()
    var caps = false
    var qr: QR? = null
    var status: LoginStatus? = null
    var dialog = ""
    val step get() = when (route) {
        // The browse layer is 1536x1152. Two 3-column rows fit below the
        // hero, so keep both rows in the first home page instead of leaving
        // the lower half of the window unused.
        HOME -> 6
        PARTS, FOLDERS -> 8
        COMMENTS -> 3
        LOCAL -> 4
        else -> 6
    }
    fun selected(): Video? {
        val info = meta ?: return seed
        val p = info.parts.getOrNull(part) ?: return info.video
        return info.video.copy(part=p.index,cid=p.cid,duration=p.seconds,
            subtitle=if(info.parts.size>1) p.label else "",
            position=if (p.cid==seed?.cid) seed?.position ?: 0L else 0L)
    }
}

class Portal(val host: PortalHost, val api: Catalogue, val shelf: Shelf) {
    private val stack = mutableListOf(Page(HOME))
    val page: Page get() = stack.last()
    val canGoBack get() = stack.size > 1
    var member: Member? = null
        private set
    var active = false
        private set
    private var destroyed = false
    private var playingRequest = 0
    private var authCheck = 0
    private var hintSequence = 0
    private var suggests = 0
    private var started = false
    var message = ""
        private set
    var resolving = false
        private set
    var targets = emptyList<Hit>()
        private set
    private var serial = 0

    private fun render() {
        if (active && !destroyed) host.redraw()
    }
    private fun problem(e: Throwable): String = when (e) {
        is Problem -> e.hint
        is java.net.SocketTimeoutException -> "请求超时，请稍后重试"
        is java.io.IOException -> "网络连接失败，请检查 Wi-Fi"
        else -> "这次没有取到内容，请重试"
    }
    private fun <T> async(task: () -> T, complete: (Result<T>) -> Unit) {
        host.background {
            val answer = runCatching(task)
            host.later(0) { if (!destroyed) complete(answer) }
        }
    }
    fun hint(label: String) {
        val id = ++hintSequence
        message = label
        render()
        host.later(2600) { if (hintSequence == id) { message=""; render() } }
    }
    fun show(checkAccount: Boolean = true) {
        if (destroyed) return
        active = true
        if (!started) {
            started = true
            if (checkAccount) refreshMember()
            load(page)
        } else {
            updateLocal(page)
            if(page.route==DETAIL) page.seed?.let { v ->
                val past=shelf.history.firstOrNull { it.id==v.id }
                if (past!=null) page.seed=past
            }
            render()
        }
    }
    fun hide() {
        active = false
        clearTransient()
        page.focus=""
        page.dialog=""
        if (page.route == ACCOUNT) {
            cancelCode(page)
            if (canGoBack) stack.removeAt(stack.lastIndex)
        }
        targets = emptyList()
    }
    fun close() {
        destroyed = true
        hide()
        stack.clear()
    }
    private fun clearTransient() {
        playingRequest++
        resolving = false
        suggests++
        hintSequence++
        message = ""
    }
    private fun replace(p: Page) {
        stack.forEach { if (it.route == ACCOUNT) cancelCode(it) }
        stack.clear()
        stack.add(p)
    }
    private fun leave() {
        if (page.route == ACCOUNT) cancelCode(page)
        clearTransient()
        page.dialog = ""
        page.focus = ""
    }
    private fun push(p: Page, reset: Boolean = false) {
        leave()
        if (reset) replace(p) else {
            if (stack.size >= 16) stack.removeAt(1)
            stack.add(p)
        }
        load(p)
    }
    fun go(route: Route) {
        if (page.route == route) {
            if (route==HOME && page.query.isNotEmpty()) topic("")
            else if (route in feeds && !page.waiting) load(page,true)
            return
        }
        if (route == HOME) {
            if (stack[0].route == HOME) {
                leave()
                while (stack.size>1) stack.removeAt(stack.lastIndex)
                updateLocal(page)
                render()
            } else push(Page(HOME),true)
        } else if (route in tabs) {
            leave()
            while (stack.size>1) stack.removeAt(stack.lastIndex)
            stack.add(Page(route))
            load(page)
        } else push(Page(route))
    }
    fun back() {
        if (resolving) { clearTransient(); render(); return }
        if (page.dialog.isNotBlank()) { page.dialog="";page.focus="";render();return }
        if (!canGoBack) {
            if (host.options().current.isNotBlank()) host.act(Action.RESUME)
            else confirm("exit")
            return
        }
        leave()
        stack.removeAt(stack.lastIndex)
        updateLocal(page)
        render()
    }
    fun confirm(type: String) { page.dialog=type;page.focus="";render() }
    fun accept() {
        val mode = page.dialog
        page.dialog=""
        page.focus=""
        when (mode) {
            "exit" -> host.act(Action.EXIT)
            "history" -> {
                shelf.clearHistory()
                host.act(Action.CLEAR_HISTORY)
                updateLocal(page)
                hint("已清除本机观看历史")
            }
            "terms" -> { shelf.clearTerms();hint("已清除搜索记录") }
            "logout" -> {
                ++authCheck
                api.signOut()
                member=null
                push(Page(HOME),true)
                hint("已退出本机账号")
            }
        }
    }
    private fun updateLocal(p: Page): Boolean {
        val all = when (p.route) {
            LOCAL -> host.files()
            HISTORY -> shelf.history
            SAVED -> shelf.saved
            LATER -> shelf.later
            else -> return false
        }
        p.list.clear()
        p.list.addAll(all)
        p.number = minOf(p.number,(p.list.size - 1).coerceAtLeast(0) / p.step)
        if(p.scrollY>=0)p.scrollY=p.scrollY.coerceAtMost(p.limit(p.list.size))
        return true
    }
    private fun useful(p: Page, n: Int) = !destroyed && stack.contains(p) && p.request == n

    private fun load(p: Page, reset: Boolean = false, advance: Boolean = false) {
        val startPage=p.number
        if (reset) {
            p.scrollY=-1
            p.offsets.clear()
            p.offsets.add(0)
            p.list.clear()
            p.replies=emptyList()
            p.batch=0
            p.number=0
            p.cursor=""
            p.source=""
            p.hasNext=false
        }
        p.focus=""
        p.error=""
        if (updateLocal(p) || (p.route in accountPages && member == null)) { render();return }
        when (p.route) {
            DETAIL -> loadDetail(p)
            FOLDERS -> {
                val n = ++p.request
                p.waiting=true
                async({ api.folders() }) { r ->
                    if (useful(p,n)) {
                        p.waiting=false
                        r.onSuccess { p.folders=it }.onFailure { p.error=problem(it) }
                        render()
                    }
                }
            }
            COMMENTS -> {
                val n = ++p.request
                val aid = p.meta?.aid ?: return
                val batch = p.batch+1
                p.waiting=true
                async({ api.comments(aid,batch) }) { r ->
                    if (useful(p,n)) {
                        p.waiting=false
                        r.onSuccess {
                            p.replies = p.replies + it
                            p.batch=batch
                            p.hasNext=it.size>=12
                            if (advance && p.number==startPage && it.isNotEmpty()) p.advance(p.replies.size-it.size)
                        }.onFailure { p.error=problem(it) }
                        render()
                    }
                }
            }
            in feeds -> {
                val n = ++p.request
                val endpoint=when {
                    p.route==HOME && p.query.isNotEmpty() -> RESULTS
                    p.source=="热门精选" -> POPULAR
                    else -> p.route
                }
                val request = Request(endpoint,p.batch+1,p.query,p.cursor)
                p.waiting=true
                async({
                    if (request.route != HOME) api.feed(request) else {
                        val result = runCatching { api.feed(request) }.getOrNull()
                        if (result != null && result.videos.isNotEmpty()) result
                        else api.feed(request.copy(route=POPULAR)).copy(source="热门精选")
                    }
                }) { r ->
                    if (useful(p,n)) {
                        p.waiting=false
                        r.onSuccess { result ->
                            val before = p.list.size
                            val shown = entries(p).size
                            val ids = p.list.mapTo(mutableSetOf()) { it.id }
                            p.list.addAll(result.videos.filter { ids.add(it.id) })
                            p.cursor=result.cursor
                            if (result.source.isNotEmpty()) p.source=result.source
                            p.hasNext=result.more && (p.list.size > before || (result.cursor.isNotBlank() && request.cursor != result.cursor))
                            p.batch++
                            if (advance && p.number==startPage && shown>0 && entries(p).size>shown) p.advance(shown)
                            if (advance && p.list.size == before && p === page) hint("本批没有新的内容")
                        }.onFailure {
                            p.error=problem(it)
                            if (it is Problem && it.code == -101 && p.route in accountPages) member=null
                        }
                        render()
                    }
                }
            }
            else -> {}
        }
        render()
    }
    fun retry() { if (page.route == ACCOUNT) code() else load(page,advance=page.number>0 || page.list.isNotEmpty()) }
    fun refresh() { if (!page.waiting) {host.refreshImages();load(page,reset=true)} }
    fun topic(query:String) {
        if (page.route!=HOME) return
        page.dialog=""
        page.query=query
        load(page,reset=true)
    }
    fun scroll(pixels:Int):Boolean {
        val p=page
        if(!active || pixels==0 || p.dialog.isNotEmpty() || resolving)return false
        if(p.route !in feeds && p.route !in setOf(PARTS,FOLDERS,LOCAL,COMMENTS,INTRO,HISTORY,SAVED,LATER))
            return false
        val total=if(p.route==INTRO)p.introLines else total(p)
        val max=p.limit(total)
        if(max==0 && !p.hasNext)return false
        val start=when {
            p.scrollY>=0 -> p.scrollY
            p.route==INTRO -> p.number*11*p.pitch
            p.route==HOME && p.number>0 -> p.number*p.pitch
            else -> p.offset/p.columns*p.pitch
        }
        val next=(start+pixels).coerceIn(0,max)
        if(next!=p.scrollY){
            p.scrollY=next
            p.focus=""
            render()
        }
        if(pixels>0 && next>=max-p.pitch && p.hasNext && !p.waiting && p.error.isEmpty())
            load(p)
        return true
    }
    fun more(delta: Int) {
        val p=page
        if (p.scrollY>=0) { scroll(delta*p.pitch*(p.step/p.columns));return }
        if (delta < 0 && p.number > 0) {
            p.number--
            p.focus=""
            p.error=""
            render()
        } else if (delta > 0) {
            if (p.end < total(p)) { p.advance(p.end);p.focus="";render() }
            else if (p.hasNext && !p.waiting) load(p,advance=true)
        }
    }
    fun total(p: Page) = when(p.route) {
        PARTS -> p.meta?.parts?.size ?: 0
        FOLDERS -> p.folders.size
        COMMENTS -> p.replies.size
        else -> entries(p).size
    }
    fun hero(p: Page): Video? {
        if (p.query.isNotEmpty() && p.list.isNotEmpty()) {
            // A topic is an explicit choice. Give the wide feature to a short, readable
            // title among the first results, keeping every other video in its original order.
            return p.list.take(6).minByOrNull { it.title.length }
        }
        val recent = shelf.history.firstOrNull { it.position > 0 && (!it.local || host.files().any { f -> f.id==it.id }) }
        return recent ?: host.files().firstOrNull { it.position>0 } ?: p.list.firstOrNull() ?: host.files().lastOrNull()
    }
    fun entries(p: Page): List<Video> {
        if (p.route != HOME) return p.list
        val id = hero(p)?.id
        return p.list.filterNot { it.id == id }
    }

    fun detail(v: Video) {
        val fresh = shelf.progress(v)
        push(Page(DETAIL,seed=fresh))
    }
    private fun loadDetail(p: Page) {
        val v=p.seed ?: return
        if (v.local) {
            p.meta=Info(v,emptyList(),if (v.id == "demo") "内置 1080P 测试片，用于对比 2D 原画和三档实时立体效果。"
                else "来自这台头显。播放时可切换音轨、调节银幕大小和立体强度。")
            return
        }
        val n=++p.request
        p.waiting=true
        async({ api.detail(v.id) }) { r ->
            if (!useful(p,n)) return@async
            p.waiting=false
            r.onSuccess { info ->
                p.meta=info
                p.part=info.parts.indexOfFirst { it.cid==v.cid }.coerceAtLeast(0)
            }.onFailure { p.error=problem(it) }
            render()
        }
    }
    fun sub(route: Route) {
        val p=page
        val child=Page(route,p.seed?.id.orEmpty(),p.seed)
        child.meta=p.meta
        child.part=p.part
        if (route==PARTS) child.number=p.part/child.step
        push(child)
    }
    fun part(index: Int) {
        if (page.route==PARTS) back()
        if (page.route==DETAIL && index in (page.meta?.parts?.indices ?: IntRange.EMPTY)) {
            page.part=index
            render()
        }
    }
    fun folder(group: Group) {
        val p=Page(FAVORITES,group.id.toString())
        p.title=group.title
        push(p)
    }
    fun mark(v: Video, bookmark: Boolean) {
        val added=shelf.toggle(v,bookmark)
        val text=if (bookmark) "本机收藏" else "本机稍后看"
        updateLocal(page)
        hint(if(added) "已加入$text" else "已从${text}移除")
    }
    fun quality(qn: Int) { shelf.preference=qn;render() }
    fun play(item: Video, stereo: Boolean = true, restart: Boolean = false) {
        if (resolving) return
        val pos=if (restart) 0L else item.position * 1000L
        if (item.local) { host.start(item,null,stereo,pos);return }
        val n=++playingRequest
        val qn=shelf.preference
        val p=page
        p.focus=""
        resolving=true
        render()
        async({
            val v=if (item.cid<=0) {
                val info=api.detail(item.id)
                val part=info.parts.first()
                info.video.copy(cid=part.cid,duration=part.seconds)
            } else item
            v to api.stream(v.id,v.cid,qn)
        }) { r ->
            if (!active || playingRequest!=n || p!==page) return@async
            resolving=false
            r.onSuccess { (v,t) -> host.start(v,t,stereo,pos) }.onFailure { hint(problem(it)) }
        }
    }
    fun type(text: String) {
        if (page.route!=SEARCH) return
        val p=page
        val q=text.replace(Regex("[\\r\\n\\t]"), " ").take(96)
        p.query=q
        val id=++suggests
        p.suggestions=emptyList()
        render()
        if (q.isBlank() || Bili.idPattern.containsMatchIn(q)) return
        // A short debounce keeps controller typing responsive. Ignore late suggestions.
        host.later(400) {
            if (!active || id!=suggests || page!==p) return@later
            async({ api.suggestions(q) }) { r ->
                if (active && page===p && id==suggests) {
                    p.suggestions=r.getOrDefault(emptyList())
                    render()
                }
            }
        }
    }
    fun search(term: String) {
        val s=term.trim().take(96)
        if (s.isEmpty()) { hint("请输入关键词或 BV 号"); return }
        val bv=Bili.idPattern.find(s)?.value
        shelf.remember(bv ?: s)
        if (bv!=null) detail(Video(bv,bv)) else push(Page(RESULTS,s))
    }
    fun editSearch() {
        val q=page.query
        if (canGoBack && stack[stack.size-2].route==SEARCH) back() else push(Page(SEARCH))
        type(q)
    }
    private fun authFailure(default:AuthEvent,error:Throwable?) {
        val p=error as? Problem
        val status=p?.code ?: when(error) {
            is java.net.SocketTimeoutException -> -10001
            is java.io.IOException -> -10002
            is org.json.JSONException -> -10003
            null -> -101
            else -> -10004
        }
        host.auth(p?.authEvent ?: default,status)
    }
    fun refreshMember(afterScan: Boolean = false) {
        val n=++authCheck
        val origin=page
        val request=origin.request
        fun current()=authCheck==n && !destroyed &&
            (!afterScan || (active && page===origin && page.route==ACCOUNT && origin.request==request))
        fun verify(attempt:Int){
            if(!current())return
            async({ api.member() }) { r ->
                if(!current())return@async
                val next=r.getOrNull()
                val err=r.exceptionOrNull()
                if(next==null && afterScan && attempt<2 && (err==null || err is java.io.IOException)) {
                    authFailure(AuthEvent.VERIFY_RETRY,err)
                    host.later(if(attempt==0)800 else 2000){ verify(attempt+1) }
                    return@async
                }
                if(r.isSuccess)member=next
                if(next!=null){
                    host.auth(if(afterScan) AuthEvent.SIGNED_IN else AuthEvent.RESTORED)
                    if(afterScan)back()
                    if(page.route in accountPages && !page.waiting)load(page,true)
                    if(afterScan)hint("已成功登录")
                }else if(afterScan){
                    authFailure(AuthEvent.VERIFY_FAILED,err)
                    origin.waiting=false
                    origin.error=if(err==null) "手机已确认，账号状态还未同步" else problem(err)
                }else authFailure(AuthEvent.RESTORE_FAILED,err)
                render()
            }
        }
        verify(0)
    }
    fun verifyAgain() {
        val p=page
        if(!active||p.route!=ACCOUNT||p.status!=LoginStatus.SUCCESS||p.waiting)return
        p.error=""
        p.waiting=true
        render()
        refreshMember(true)
    }
    private fun cancelCode(p: Page) {
        p.request++
        p.qr=null
        p.dialog=""
        p.status=null
        p.waiting=false
        api.cancelLogin()
    }
    fun signIn() {
        go(ACCOUNT)
        if(host.autoCode()) code()
    }
    fun code() {
        if (page.route!=ACCOUNT || !active || page.waiting) return
        val p=page
        cancelCode(p)
        val n=++p.request
        p.waiting=true
        p.error=""
        render()
        async({ api.loginCode() }) { r ->
            if (!active || page!==p || !useful(p,n)) return@async
            p.waiting=false
            r.onSuccess {
                host.auth(AuthEvent.QR_READY)
                p.qr=it;p.status=LoginStatus.WAITING;poll(p,n,it,0)
            }.onFailure { authFailure(AuthEvent.QR_FAILED,it);p.error=problem(it) }
            render()
        }
    }
    private fun poll(p: Page,n: Int,qr: QR,times: Int,failures:Int=0) {
        host.later(2500) {
            if (!active || !useful(p,n) || page!==p) return@later
            async({ if (times>=72) LoginStatus.EXPIRED else api.poll(qr) }) { r ->
                if (!active || !useful(p,n) || page!==p) return@async
                val old=p.status
                r.onSuccess {
                    p.status=it
                    when (it) {
                          LoginStatus.EXPIRED -> { host.auth(AuthEvent.EXPIRED);p.qr=null }
                          LoginStatus.SCANNED -> {
                              if(old!=it)host.auth(AuthEvent.PHONE_SCANNED)
                              poll(p,n,qr,times+1)
                          }
                          LoginStatus.SUCCESS -> {
                              host.auth(AuthEvent.PHONE_CONFIRMED)
                              p.qr=null;p.dialog="";p.waiting=true;refreshMember(true)
                          }
                        else -> poll(p,n,qr,times+1)
                    }
                }.onFailure {
                    if (it is java.io.IOException && failures<2 && times<72) {
                        poll(p,n,qr,times+1,failures+1)
                    } else {
                          authFailure(AuthEvent.POLL_FAILED,it)
                          p.error=problem(it);p.qr=null;p.status=null
                    }
                }
                if (p.qr==null && p.dialog=="qrZoom") p.dialog=""
                if (old!=p.status) render()
            }
        }
    }

    /** Registered along with the image, so a hit from a previous screen cannot open a new card. */
    fun draw(canvas: Surface2D) {
        val result=Pages(this,canvas).draw()
        if (targets.map { it.key to it.box } != result.map { it.key to it.box }) {
            serial = if (serial>=10_000_000) 1 else serial+1
        }
        result.forEachIndexed { i,h -> h.id=if(h.key=="spaceDepth") SPACE_DEPTH_TRACK_ID else 10000+serial*128+i }
        targets=result
    }
    fun rects(): IntArray {
        val out=IntArray(targets.size*5)
        targets.forEachIndexed { i,t ->
            val k=i*5
            out[k]=t.id
            out[k+1]=t.box.x
            out[k+2]=t.box.y
            out[k+3]=t.box.r
            out[k+4]=t.box.b
        }
        return out
    }
    fun click(id: Int) {
        if (!active) return
        val t=targets.firstOrNull { it.id==id } ?: return
        page.focus=""
        t.press()
    }
    /** Update the continuous 3D depth control while the pointer is dragging. */
    fun drag(id: Int, x: Int, phase: Int): Boolean {
        if (!active) return false
        val t=targets.firstOrNull { it.id==id } ?: return false
        if (t.key != "spaceDepth") return false
        val value=((x-t.box.x)*60f/t.box.w+75f).toInt().coerceIn(75,135)
        host.act(Action.SPACE_DEPTH,value)
        return true
    }
    fun press(key: String) {
        if (active) targets.firstOrNull { it.key==key }?.press?.invoke()
    }
    fun key(k: Int) {
        if (!active) return
        if (k==2) { back(); return }
        if(k==5 && page.focus.isEmpty() && page.dialog.isNotEmpty()){
            targets.firstOrNull{it.key=="accept"}?.let{it.press();return}
        }
        if (k==10 && host.options().current.isNotEmpty()) { host.act(Action.RESUME);return }
        val focus=targets.firstOrNull { it.key == page.focus }
        val first=targets.firstOrNull { it.primary } ?: targets.firstOrNull()
        if (k==5) { (focus ?: first)?.press?.invoke(); return }
        if (k !in 6..9) return
        if ((k==8||k==9) && scroll(if(k==8)-168 else 168))return
        val next=if (focus==null) first else {
            val horizontal=k==6 || k==7
            val sign=if(k==6 || k==8) -1 else 1
            val a=focus.box
            targets.mapNotNull {
                val b=it.box
                val dx=b.cx-a.cx
                val dy=b.cy-a.cy
                val forward=(if(horizontal) dx else dy) * sign
                if (forward<14) return@mapNotNull null
                val offset=kotlin.math.abs(if (horizontal) dy else dx)
                val overlap=if (horizontal) (a.h+b.h)/2 else (a.w+b.w)/2
                val penalty=(offset-overlap).coerceAtLeast(0)
                it to (forward+offset*.45+penalty*3)
            }.minByOrNull { it.second }?.first
        }
        if (next!=null) {page.focus=next.key;render()}
        else if (page.dialog.isEmpty() && !resolving && page.route!=INTRO) {
            if (k==9 || k==7) more(1) else more(-1)
        }
    }
    companion object {
        // Kept outside the rolling target-id range and clear of Cinema's
        // button ids (118 is the playback OPTIONS button) so native gesture
        // code can recognize this continuous control across redraws.
        const val SPACE_DEPTH_TRACK_ID=199
        val topics=listOf("","海洋纪录片","航拍中国","城市漫步","星空延时","音乐现场","山地骑行","数码影像")
        val tabs=listOf(HOME,POPULAR,FOLLOW,LATER)
        val feeds=setOf(HOME,POPULAR,RESULTS,RELATED,FOLLOW,CLOUD_HISTORY,CLOUD_LATER,FAVORITES)
        val accountPages=setOf(FOLLOW,FOLDERS,FAVORITES,CLOUD_HISTORY,CLOUD_LATER)
    }
}

data class Box(val x:Int, val y:Int, val w:Int, val h:Int) {
    val cx get()=x+w/2
    val cy get()=y+h/2
    val r get()=x+w
    val b get()=y+h
    fun inset(gap:Int)=Box(x+gap,y+gap,w-2*gap,h-2*gap)
}
class Hit(val key:String, val box:Box, val primary:Boolean, val press:()->Unit) {
    var id=0
}

