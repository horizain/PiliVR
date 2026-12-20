package dev.pilivr.zipplayer

import dev.pilivr.zipplayer.Route.*
import java.util.Locale
import kotlin.math.min
import kotlin.math.roundToInt

/** The 4:3 selection window. The public catalog and local library share one navigation model. */
class Pages(private val ui: Portal, private val c: Surface2D) {
    private val p=ui.page
    private val o=ui.host.options()
    private val m=ui.member
    private val hits=mutableListOf<Hit>()
    private val frame=Box(3,3,1530,1146)
    private val full=Box(0,0,1536,1152)
    private val root=p.route in Portal.tabs
    private val colorDark=0xff0e2436.toInt()
    private val levels=listOf("2D 原画","轻微","标准","增强")
    private var moving=false
    private fun beginList(){
        if(p.scrollY<0)return
        moving=true
        c.beginList(p.top,p.bottom,p.scrollY)
    }
    private fun endList(n:Int){
        if(!moving)return
        c.endList()
        moving=false
        val max=p.limit(n)
        if(max>0){
            val length=p.bottom-p.top-20
            val bar=(length*length/(length+max)).coerceIn(42,length)
            val y=p.top+10+((length-bar)*p.scrollY.toDouble()/max).toInt()
            c.fill(Box(1500,y,5,bar),3,0x8affffff.toInt())
        }
    }
    private inline fun <T> rows(all:List<T>,top:Int,draw:(Int,T)->Unit) {
        if(p.scrollY<0){
            p.visible(all).forEachIndexed(draw)
            return
        }
        val first=((p.scrollY+p.top-top)/p.pitch).coerceAtLeast(0)*p.columns
        val end=(((p.scrollY+p.bottom-top)/p.pitch)+1)*p.columns
        for(i in first until min(end,all.size))draw(i,all[i])
    }
    private fun hit(key:String,b:Box,primary:Boolean=false,press:()->Unit) {
        if(moving){
            val y=maxOf(p.top,b.y-p.scrollY)
            val h=minOf(p.bottom,b.b-p.scrollY)-y
            if(h>=48)hits.add(Hit(key,b.copy(y=y,h=h),primary,press))
        } else hits.add(Hit(key,b,primary,press))
    }
    private fun cut(s:String,width:Int,size:Int,bold:Boolean=false):String {
        if(s.isEmpty() || c.measure(s,size,bold)<=width) return s
        var low=0
        var high=s.length
        while(low<high) {
            val mid=(low+high+1)/2
            if(c.measure(s.take(mid)+"…",size,bold)<=width) low=mid else high=mid-1
        }
        if(low>0 && s[low-1].isHighSurrogate()) low--
        return s.take(low)+"…"
    }
    private fun line(s:String,x:Int,y:Int,size:Int,width:Int,color:Int=INK,bold:Boolean=false) {
        if(s.isNotEmpty()) c.text(cut(s,width,size,bold),x.toFloat(),y.toFloat(),size,color,bold)
    }
    private fun center(s:String,x:Int,y:Int,size:Int,width:Int,color:Int=INK,bold:Boolean=false) {
        val text=cut(s,width,size,bold)
        c.text(text,x-c.measure(text,size,bold)*.5f,y.toFloat(),size,color,bold)
    }
    private fun lines(raw:String,size:Int,width:Int,bold:Boolean=false,n:Int=1000):List<String> {
        var s=raw.trim()
        val out=mutableListOf<String>()
        while(s.isNotEmpty() && out.size<n) {
            val part=s.take(120)
            if(c.measure(part,size,bold)<=width && part.length==s.length) {out.add(part);break}
            val t=cut(part,width,size,bold).removeSuffix("…")
            var len=t.length.coerceAtLeast(1)
            if (len<s.length && s[len].isLowSurrogate()) len++
            val space=s.take(len).lastIndexOf(' ')
            if (space>len*.7) len=space+1
            out.add(if(out.size==n-1 && len<s.length) cut(s,width,size,bold) else s.take(len).trimEnd())
            s=s.drop(len).trimStart()
        }
        return out
    }
    private fun glass(b:Box,r:Int=26,on:Boolean=false) {
        c.gradient(b,r,if(on) 0x39ffffff else 0x16ffffff,if(on) 0x21ffffff else 0x09ffffff)
        c.edge(b,r,if(on) 0x66ffffff else LINE,1.4f)
    }
    private fun button(key:String,b:Box,label:String,icon:Icon?=null,on:Boolean=false,primary:Boolean=false,
                       size:Int=26,filled:Boolean=false,press:()->Unit) {
        val choice=key.substringBefore(":") in setOf("depth","level","quality","qn","topic","map")
        c.veil(b,filled || on,if(choice)b.cy else 0)
        val ink=if(choice&&!on&&!filled)0xbfffffff.toInt() else -1
        val sym=min(size+4,b.h-22)
        val gap=if (icon!=null && label.isNotEmpty()) sym+12 else 0
        val str=cut(label,b.w-22-gap,size,filled||on)
        val left=b.cx-((c.measure(str,size,filled||on)+gap)/2).roundToInt()
        if (icon!=null) c.icon(icon,if(label.isEmpty()) b.cx else left+sym/2,b.cy,sym,ink)
        if (str.isNotEmpty()) c.text(str,(left+gap).toFloat(),b.cy+size*.36f,size,ink,filled||on)
        hit(key,b,primary,press)
    }
    private fun circle(key:String,x:Int,y:Int,icon:Icon,selected:Boolean=false,diameter:Int=64,press:()->Unit) {
        button(key,Box(x,y,diameter,diameter),"",icon,selected,size=28,press=press)
    }
    private fun tinyBadge(s:String,x:Int,y:Int,ink:Int=PALE) {
        val width=(c.measure(s,21,true)+28).roundToInt()
        c.fill(Box(x,y,width,38),12,0xba071522.toInt())
        center(s,x+width/2,y+27,21,width-10,ink,true)
    }
    private fun emblem(x:Int,y:Int) {
        c.icon(Icon.PLAY,x+17,y,38,MINT)
        line("PiliVR",x+49,y+14,40,158,INK,true)
    }
    private fun avatar(ref:String,b:Box) {
        c.fill(b,b.h,0x13ffffff)
        if (ref.isBlank() || !c.photo(ref,b,b.h)) c.icon(Icon.ACCOUNT,b.cx,b.cy,(b.h*.57f).toInt(),INK)
        c.edge(b,b.h,0x55ffffff,1.6f)
    }
    private fun cover(v:Video,b:Box,r:Int=24) {
        val ref=if(v.local) v.id else v.poster
        val shade=when ((v.id.hashCode() and Int.MAX_VALUE)%4) {
            0 -> 0xff24657d.toInt()
            1 -> 0xff504e83.toInt()
            2 -> 0xff256a67.toInt()
            else -> 0xff484b74.toInt()
        }
        c.gradient(b,r,shade,0xff142638.toInt(),true)
        if (ref.isEmpty() || !c.photo(ref,b,r)) {
            val x=b.cx
            val y=b.cy
            val d=min(b.h/2,b.w/3)
            c.fill(Box(x-d/2,y-d/2,d,d),d,0x14ffffff)
            c.edge(Box(x-d/2,y-d/2,d,d),d,0x44fbffff,1.6f)
            c.icon(if(v.id=="demo") Icon.PLAY else Icon.SCREEN,x,y,(d*.48).toInt(),0xb3ecffff.toInt())
        }
        c.edge(b,r,0x35ffffff,1.25f)
    }
    private fun header() {
        val canResume=o.current.isNotBlank() && p.route==HOME
        if(!root || canResume) {
            circle("back",40,24,Icon.BACK) { ui.back() }
            if (root) emblem(127,56) else {
                line(p.route.title,128,69,34,238,INK,true)
                hit("heading",Box(119,24,234,64)) { ui.back() }
            }
        } else {
            emblem(56,56)
            hit("brand",Box(43,19,224,72)) { ui.go(HOME) }
        }
        val labels=Portal.tabs
        val left=368
        labels.forEachIndexed { i,route ->
            val b=Box(left+i*155,23,146,65)
            val selected=p.route==route || (route==LATER && p.route==CLOUD_LATER)
            if (selected) c.veil(b,true,1)
            center(route.title,b.cx,b.cy+11,30,138,if(selected) -1 else 0xbaffffff.toInt(),selected)
            hit("tab:"+route,b) {ui.go(route)}
        }
        button("local",Box(1104,24,146,64),"本地",Icon.LOCAL,p.route==LOCAL) {ui.go(LOCAL)}
        circle("search",1270,24,Icon.SEARCH,p.route in listOf(SEARCH,RESULTS)) {
            if (p.route==RESULTS) ui.editSearch() else ui.go(SEARCH)
        }
        circle("settings",1352,24,Icon.SLIDERS,p.route==SETTINGS) {ui.go(SETTINGS)}
        val av=Box(1434,24,64,64)
        avatar(m?.avatar.orEmpty(),av)
        if(p.route==PROFILE) c.edge(av,64,MINT,3f)
        hit("profile",av) {ui.go(PROFILE)}
    }
    private fun pager(y:Int,total:Int=ui.total(p),step:Int=p.step,prev:()->Unit={ui.more(-1)},next:()->Unit={ui.more(1)}) {
        if(p.scrollY>=0){
            if(p.scrollY>0)circle("prev",1264,y,Icon.UP,diameter=54){ui.scroll(-p.pitch)}
            if(p.scrollY<p.limit(total)||p.hasNext)circle("next",1437,y,Icon.DOWN,diameter=54){ui.scroll(p.pitch)}
            return
        }
        val more=p.hasNext || (if (p.route==INTRO) (p.number+1)*step else p.end)<total
        val before=p.number>0
        val size=54
        if (before) circle("prev",1264,y,Icon.BACK,diameter=size,press=prev)
        if (more && !p.waiting) circle("next",1437,y,Icon.NEXT,diameter=size,press=next)
        val info=when {
            p.waiting -> "加载中"
            p.hasNext -> "第 ${p.number+1} 页"
            total>step -> "${p.number+1} / ${maxOf(p.offsets.size,(total+step-1)/step)}"
            else -> ""
        }
        center(info,1377,y+36,23,112,SUB)
    }
    private fun progress(v:Video,b:Box) {
        if(v.position<=0 || v.duration<=0) return
        c.fill(b,b.h,0x4fd7eeff)
        c.fill(b.copy(w=(b.w*v.position.toDouble()/v.duration).roundToInt().coerceIn(4,b.w)),b.h,MINT)
    }
    private fun card(v0:Video,index:Int,b:Box,primary:Boolean=false) {
        val v=if (p.route in listOf(HISTORY,CLOUD_HISTORY)) v0 else ui.shelf.progress(v0)
        if (p.focus=="card:"+index+":"+v.id) {
            c.fill(b,22,0x35ffffff)
            c.edge(b,22,0x99202126.toInt(),2.0f)
        }
        val im=b.copy(h=b.h-84)
        cover(v,im,22)
        if (v.duration>0) {
            val time=duration(v.duration)
            val w=(c.measure(time,21,true)+24).roundToInt()
            c.fill(Box(im.r-w-12,im.b-51,w,38),13,0xc209131e.toInt())
            center(time,im.r-12-w/2,im.b-24,21,w-10,INK,true)
        }
        if (v.position>0) {
            tinyBadge("已看 "+duration(v.position),im.x+13,im.y+12,MINT)
            progress(v,Box(im.x+16,im.b-8,im.w-32,5))
        } else if(v.local) tinyBadge(if (v.id=="demo") "测试片" else "本地",im.x+14,im.y+12)
        line(v.label,b.x+5,im.b+39,28,b.w-10,INK,true)
        val views=if(v.views>0) "   ·   "+count(v.views)+" 播放" else ""
        val by=if(v.creator.isEmpty()) (if(v.local) "PICO 4 Ultra" else "哔哩哔哩") else v.creator
        line(by+views,b.x+5,im.b+74,23,b.w-10,SUB)
        hit("card:$index:${v.id}",b,primary){ui.detail(v)}
    }
    private fun home() {
        beginList()
        val v=ui.hero(p)
        if(p.scrollY<430){
        // Keep the feature panel on the same horizontal rails as the card
        // grid. A narrower feature panel made the home window look empty and
        // caused the image crop to change when the window was resized.
        val hero=Box(46,155,1444,340)
        c.fill(hero,29,0xff092a3c.toInt())
        if (v!=null) {
            val image=Box(520,155,970,340)
            cover(v,image,29)
            c.gradient(Box(image.x-2,155,500,340),0,0xff092a3c.toInt(),0x00092a3c,true)
            c.gradient(hero,29,0x04041016,0x45030c14)
            val size=when {
                c.measure(v.label,62,true)<720 -> 62
                c.measure(v.label,51,true)<770 -> 51
                else -> 40
            }
            val ls=lines(v.label,size,765,true,2)
            if (ls.size>1) {
                line(ls[0],95,231,size,650,INK,true)
                line(ls[1],95,282,size,650,INK,true)
            } else line(ls.firstOrNull().orEmpty(),95,268,size,650,INK,true)
            val tag=when {
                v.position>0 -> "已看 "+duration(v.position)
                v.duration>0 -> duration(v.duration)
                v.local -> "本机视频"
                else -> v.id
            }
            line(v.creator.ifEmpty { if(v.local) "本地片库" else "哔哩哔哩" }+"    ·    "+tag,95,328,27,684,SUB)
            if (p.waiting && p.list.isEmpty() && v.id=="demo") tinyBadge("正在加载推荐",1260,132)
            val label=if(v.position>0) "3D 续播" else "3D 播放"
            button("hero:play",Box(210,352,234,73),label,Icon.PLAY,primary=true,size=31,filled=true) {ui.play(v)}
            circle("hero:later",465,352,Icon.SAVED,
                ui.shelf.later.any { it.id==v.id },73){ui.mark(v,false)}
            button("hero:info",Box(560,355,146,66),"详情",Icon.NEXT,size=25) {ui.detail(v)}
            progress(v,Box(96,459,411,7))
            hit("hero:cover:"+v.id,Box(520,161,970,331)){ui.detail(v)}
        } else {
            center(if (p.waiting) "正在准备推荐…" else "从本地视频开始",768,322,42,900,INK,true)
            button("browse",Box(634,356,268,72),"本地片库",Icon.LOCAL,filled=true){ui.go(LOCAL)}
        }
        c.edge(hero,29,0x24efffff,1.4f)
        val activeName=p.query.ifEmpty {"推荐"}
        val sections=listOf("推荐","热门","继续观看","本地")
        // Keep the topic picker available without restoring the rejected
        // “为你推荐” caption. The section rail is above the feature panel.
        button("topics",Box(46,92,150,54),"分区",Icon.LIST,size=22){ui.confirm("topics")}
        sections.forEachIndexed { i,name -> button("section:$name",Box(224+i*120,92,108,54),name,on=(activeName==name),primary=(activeName==name),size=22){ if(name=="本地") ui.go(LOCAL) else ui.topic(name) } }
        if (o.current.isNotBlank()) {
            button("return",Box(322,471,221,58),"返回播放",Icon.PLAY,size=24) {ui.host.act(Action.RESUME)}
        }
        if (!p.waiting && p.query.isEmpty()) button("refresh",Box(1140,92,100,55),"换一批",Icon.RELOAD,size=23){ui.refresh()}
        if (p.query.isNotEmpty()) button("resetTopic",Box(1140,92,100,55),"回到推荐",Icon.BACK,size=23){ui.topic("")}
        pager(530)
        }
        val cards=ui.entries(p)
        if (cards.isEmpty()) {
            if(p.waiting) placeholders(548,1)
            else {
                center(p.error.ifBlank { "暂时没有推荐" },768,663,32,1270,INK,true)
                center("本地片库和已保存的播放进度仍然可用",768,713,25,1150,SUB)
                button("retry",Box(648,748,240,63),"重新加载",Icon.RELOAD,filled=true) {ui.refresh()}
            }
        }
        rows(cards,548) { i,it ->
            card(it,i,Box(46+i%3*489,548+i/3*p.pitch,466,291))
        }
        endList(cards.size)
    }
    private fun placeholders(y:Int,n:Int) {
        for(i in 0 until n*3) {
            val x=46+i%3*489
            val top=y+i/3*310
            c.gradient(Box(x,top,466,199),22,0x27d4f0ff,0x0bc6eaff,true)
            c.fill(Box(x+4,top+221,314,20),10,0x22ffffff)
            c.fill(Box(x+4,top+259,178,15),8,0x15ffffff)
        }
    }

    private fun empty(icon:Icon,title:String,detail:String,action:String,key:String="empty",onClick:()->Unit) {
        c.fill(Box(687,279,162,162),81,0x15ffffff)
        c.icon(icon,768,360,80,MINT)
        center(title,768,515,40,1390,INK,true)
        center(detail,768,572,27,1320,SUB)
        button(key,Box(624,625,288,76),action,primary=true,filled=true,size=28,press=onClick)
    }
    private fun accountRequired() {
        val by=when(p.route) {
            FOLLOW -> "关注的 UP 主更新"
            FOLDERS,FAVORITES -> "B 站收藏夹"
            CLOUD_HISTORY -> "B 站观看历史"
            else -> "B 站稍后看"
        }
        empty(Icon.ACCOUNT,"登录后查看$by","游客也可以搜索视频，使用本机历史和片单。","扫码登录","signIn"){ui.signIn()}
    }
    private fun grid() {
        val online=p.route in setOf(CLOUD_HISTORY,CLOUD_LATER,FOLDERS,FAVORITES)
        when (p.route) {
            RESULTS -> {
                val field=Box(46,127,938,68)
                glass(field,34)
                c.icon(Icon.SEARCH,84,161,31,SUB)
                line(p.query,119,172,30,823,INK,true)
                hit("edit",field){ui.editSearch()}
            }
            LATER,CLOUD_LATER,HISTORY,CLOUD_HISTORY,SAVED,FOLDERS -> {
                val local=when(p.route) {
                    HISTORY,CLOUD_HISTORY -> HISTORY
                    LATER,CLOUD_LATER -> LATER
                    else -> SAVED
                }
                val remote=when(local) { HISTORY->CLOUD_HISTORY; LATER->CLOUD_LATER; else->FOLDERS }
                line(local.title,49,177,35,238,INK,true)
                button("device",Box(296,131,152,60),"本机",on=!online,size=25) {
                    if (online) ui.back()
                }
                button("cloud",Box(466,131,152,60),"B 站",on=online,size=25) {
                    if (!online) ui.go(remote)
                }
                if (!online && p.route==HISTORY && p.list.isNotEmpty())
                    button("clear",Box(979,131,237,60),"清除本机历史",size=24){ui.confirm("history")}
            }
            else -> {
                val name=when (p.route) {
                    POPULAR -> "全站热门"
                    FOLLOW -> "关注更新"
                    RELATED -> "相关推荐"
                    FAVORITES -> p.title
                    else -> p.route.title
                }
                line(name,49,177,36,940,INK,true)
            }
        }
        if (p.route in Portal.accountPages && m==null) {accountRequired();return}
        if (p.route in listOf(POPULAR,FOLLOW,RELATED) && !p.waiting) {
            button("refresh",Box(1051,131,175,58),"刷新",Icon.RELOAD,size=24){ui.refresh()}
        }
        pager(134)
        val total=ui.total(p)
        when {
            p.waiting && total==0 -> placeholders(218,2)
            p.error.isNotEmpty() && total==0 -> errorView()
            total==0 -> {
                val hint=when(p.route) {
                    RESULTS -> "没有找到相关视频"
                    HISTORY -> "还没有观看记录"
                    SAVED -> "还没有收藏视频"
                    LATER -> "还没有加入稍后看的视频"
                    else -> "这里暂时没有内容"
                }
                val help=when(p.route) {
                    HISTORY -> "开始播放后，可以在这里找回上次的进度。"
                    SAVED -> "在详情页点收藏，视频会保存在本机片单。"
                    LATER -> "点首页书签或详情页「稍后看」，把想看的视频留到下次。"
                    RESULTS -> "换个关键词，或输入完整的 BV 号。"
                    else -> "稍后再来，或先看其他视频。"
                }
                val find=p.route==RESULTS
                empty(if(find) Icon.SEARCH else Icon.SAVED,hint,help,if(find) "重新搜索" else "浏览推荐") {
                    if(find) ui.editSearch() else ui.go(HOME)
                }
            }
            p.route==FOLDERS -> {
                beginList()
                rows(p.folders,225) { i,it ->
                    val b=Box(47+i%2*734,225+i/2*152,708,128)
                    glass(b)
                    c.icon(Icon.LOCAL,b.x+63,b.cy,49,MINT)
                    line(it.title,b.x+120,b.cy-2,29,500,INK,true)
                    line("${it.size} 个视频",b.x+120,b.cy+37,23,436,SUB)
                    c.icon(Icon.NEXT,b.r-45,b.cy,28,SUB)
                    hit("folder:${it.id}",b,i==0){ui.folder(it)}
                }
                endList(p.folders.size)
            }
            else -> {
                beginList()
                rows(p.list,214) { i,it ->
                    card(it,i,Box(46+i%3*489,214+i/3*318,466,300),i==0)
                }
                endList(p.list.size)
            }
        }
    }
    private fun errorView() {
        empty(Icon.RELOAD,p.error,"检查网络连接，或从顶部打开本地片库。","重新加载","retry"){ui.retry()}
    }
    private fun local() {
        line("这台头显",48,177,36,377,INK,true)
        button("scanFolder",Box(742,126,220,70),"扫描文件夹",Icon.LOCAL,filled=true,size=22){ui.host.act(Action.PICK_FOLDER)}
        button("pick",Box(974,126,226,70),"打开单个文件",Icon.ADD,size=22){ui.host.act(Action.PICK)}
        pager(133)
        beginList()
        rows(p.list,219) { i,item ->
            val v=ui.shelf.progress(item)
            val b=Box(46,219+i*150,1444,133)
            glass(b,26)
            cover(v,Box(b.x+13,b.y+11,199,111),17)
            line(v.title,b.x+243,b.y+58,33,799,INK,true)
            val meta=when {
                v.id=="demo" -> "1080P   ·   12 秒   ·   内置测试"
                v.position>0 -> "已看 "+duration(v.position)+(if (v.duration>0) "   /   "+duration(v.duration) else "")
                else -> if (v.title.lowercase().matches(Regex(".*\\.(jpg|jpeg|png|webp|bmp|gif)$"))) "本地图片" else "本地视频"
            }
            line(meta,b.x+243,b.y+100,24,758,SUB)
            progress(v,Box(b.x+14,b.y+115,196,6))
            hit("card:$i:${v.id}",Box(b.x,b.y,1048,b.h),i==0){ui.detail(v)}
            button("localPlay:$i",Box(b.r-296,b.cy-35,257,70),
                if(v.position>0) "3D 续播" else "3D 播放",Icon.PLAY,size=26,filled=i==0){ui.play(v)}
        }
        endList(p.list.size)
        if (p.list.isEmpty()) empty(Icon.LOCAL,"还没有本地媒体","扫描文件夹或打开一个图片/视频文件。","扫描文件夹"){ui.host.act(Action.PICK_FOLDER)}
    }
    private fun search() {
        val field=Box(48,133,1090,85)
        glass(field,40,true)
        c.icon(Icon.SEARCH,98,175,38,INK)
        val value=p.query.ifEmpty { "输入关键词、拼音或 BV 号" }
        line(value,143,187,32,877,if(p.query.isEmpty()) SUB else INK,true)
        hit("keyboard",Box(48,133,955,85)){ui.host.act(Action.KEYBOARD)}
        if (p.query.isNotEmpty()) circle("erase",1056,144,Icon.CLOSE,diameter=61){ui.type("")}
        button("submit",Box(1160,133,328,85),"搜索视频",Icon.SEARCH,size=31,filled=true){ui.search(p.query)}
        line("手柄输入",51,291,31,310,INK,true)
        line("拼音联想选词，或打开系统键盘输入中文",283,289,24,677,SUB)
        val rows=listOf("1234567890","qwertyuiop","asdfghjkl","zxcvbnm")
        for ((i,row) in rows.withIndex()) {
            val left=48+when(i) { 2->43;3->120;else->0 }
            for ((j,letter) in row.withIndex()) {
                val b=Box(left+j*86,323+i*91,75,78)
                val key=if(p.caps) letter.uppercase() else letter.toString()
                glass(b,20)
                center(key,b.cx,b.cy+13,35,68,INK,true)
                hit("key:$letter",b,i==1 && j==3){ui.type(p.query+key)}
            }
        }
        button("shift",Box(48,596,108,78),if(p.caps)"ABC" else "abc",on=p.caps,size=26){
            p.caps=!p.caps;ui.host.redraw()
        }
        button("delete",Box(774,596,123,78),"",Icon.DELETE,size=34){
            val t=p.query
            if(t.isNotEmpty()) ui.type(t.substring(0,t.offsetByCodePoints(t.length,-1)))
        }
        button("system",Box(48,703,297,82),"系统键盘",Icon.KEYBOARD,size=28){ui.host.act(Action.KEYBOARD)}
        button("space",Box(364,703,331,82),"空格",size=26){ui.type(p.query+" ")}
        button("bv",Box(711,703,186,82),"BV",size=30){
            ui.type("BV");p.caps=true;ui.host.redraw()
        }
        c.fill(Box(942,267,2,527),1,LINE)
        val suggested=p.query.isNotBlank() && p.suggestions.isNotEmpty()
        val recent=!suggested && ui.shelf.terms.isNotEmpty()
        val chips=if (suggested) p.suggestions else if(recent) ui.shelf.terms
            else listOf("海洋纪录片","城市漫步","航拍中国","音乐现场","星空延时","山地骑行")
        line(if(suggested) "搜索联想" else if(recent) "最近搜索" else "试试这些",994,291,31,295,INK,true)
        if(recent) button("clearTerms",Box(1355,245,132,58),"清空",size=23){ui.confirm("terms")}
        chips.take(6).forEachIndexed { i,s ->
            val b=Box(986,323+i*81,500,68)
            glass(b,22)
            c.icon(if(recent) Icon.HISTORY else Icon.SEARCH,b.x+41,b.cy,26,SUB)
            line(s,b.x+76,b.cy+10,26,371,INK)
            c.icon(Icon.NEXT,b.r-33,b.cy,24,SUB)
            hit("suggest:$i",b){ui.search(s)}
        }
    }

    private fun detail() {
        val info=p.meta
        val v=p.selected() ?: return
        if(p.error.isNotEmpty()) {errorView();return}
        val im=Box(48,143,656,369)
        cover(v,im,28)
        if(v.duration>0) tinyBadge(duration(v.duration),im.r-143,im.b-60)
        progress(v,Box(im.x+18,im.b-11,im.w-36,6))
        if(p.waiting || info==null) {
            lines(v.title,39,684,true,3).forEachIndexed {i,t->line(t,755,204+52*i,39,684,INK,true)}
            line("正在加载视频信息…",756,446,29,693,SUB)
            return
        }
        val title=lines(v.title,37,724,true,2)
        title.forEachIndexed {i,s->line(s,750,188+i*49,37,730,INK,true)}
        val byTop=if(title.size==1) 223 else 263
        if (!v.local) {
            avatar(info.avatar,Box(752,byTop,54,54))
            line(v.creator,825,byTop+37,27,390,PALE,true)
            line(info.published,1285,byTop+35,25,214,SUB)
            val stats="${count(v.views)} 播放     ·     ${count(info.danmaku)} 弹幕     ·     ${v.id}"
            line(stats,752,byTop+100,24,727,SUB)
        } else {
            line(if(v.id=="demo") "PiliVR    ·    1080P  测试片" else "本地片库    ·    PICO 4 Ultra",752,byTop+41,28,707,SUB)
            line(if (v.position>0) "上次看到  "+duration(v.position) else "从头开始",752,byTop+103,26,719,MINT)
        }
        val bio=info.intro.ifBlank { "暂无简介" }
        val bioTop=if (title.size==1) 376 else 405
        lines(bio,26,702,false,2).forEachIndexed { i,s ->line(s,752,bioTop+i*37,26,707,INK) }
        if (bio.length>39) {
            line("展开简介",752,503,24,228,MINT,true)
            c.icon(Icon.NEXT,876,493,21,MINT)
            hit("intro",Box(743,459,197,60)){ui.sub(INTRO)}
        }
        if (v.position>0 && !v.local) {
            line("已看  "+duration(v.position),1156,502,25,333,MINT,true)
        }
        val action=if (v.position>0) "3D 续播" else "3D 播放"
        button("play3d",Box(48,544,323,82),action,Icon.PLAY,primary=true,size=32,filled=true){ui.play(v)}
        button("play2d",Box(390,544,314,82),"2D 原画",Icon.PLAY,size=29){ui.play(v,false)}
        val later=ui.shelf.later.any { it.id==v.id }
        val star=ui.shelf.saved.any { it.id==v.id }
        button("later",Box(48,650,317,68),if(later) "已加入稍后看" else "稍后看",Icon.CLOCK,later,size=26){ui.mark(v,false)}
        button("save",Box(383,650,321,68),if(star) "已收藏" else "收藏",Icon.STAR,star,size=26){ui.mark(v,true)}
        if(v.position>0) button("restart",Box(48,743,264,66),"从头播放",Icon.RELOAD,size=25){ui.play(v,restart=true)}
        line("ZipDepth   ${o.depth}   ·   ${levels[o.level]}",if(v.position>0) 344 else 52,787,25,372,SUB)
        if(v.local) {
            shortcut("display",Box(750,543,737,113),Icon.SCREEN,"银幕设置","单眼 ${o.eye}    ·    "+meters(o.width)+"    ·    距离 "+meters(o.distance)){ui.host.act(Action.DISPLAY)}
            shortcut("depth",Box(750,675,737,133),Icon.SLIDERS,"播放设置","立体强度、估深档位和眼距标定"){ui.go(SETTINGS)}
        } else {
            line("首选画质",753,597,27,144,SUB,true)
            val qns=listOf(0,32,64,80)
            qns.forEachIndexed { i,qn ->
                val selected=ui.shelf.preference==qn
                button("qn:$qn",Box(895+150*i,548,142,68),qualityName(qn),on=selected,filled=selected,size=24){ui.quality(qn)}
            }
            if(info.parts.size>1) {
                button("parts",Box(751,649,734,69),"选集   ${p.part+1} / ${info.parts.size}     ${v.subtitle}",Icon.LIST,size=25){ui.sub(PARTS)}
            } else line("按账号可用画质播放，实际分辨率显示在控制栏。",752,694,24,730,SUB)
            button("related",Box(751,742,346,67),"相关推荐",Icon.SCREEN,size=26){ui.sub(RELATED)}
            button("comments",Box(1113,742,372,67),"热门评论",Icon.COMMENT,size=26){ui.sub(COMMENTS)}
        }
    }
    private fun parts() {
        val meta=p.meta ?: return
        line(meta.video.title,50,174,32,1114,INK,true)
        pager(134)
        beginList()
        rows(meta.parts,218) { i,it ->
            val b=Box(48+(i%2)*733,218+(i/2)*153,708,133)
            val selected=p.part==it.index-1
            glass(b,24,selected)
            line("P${it.index}",b.x+27,b.y+59,29,121,if(selected) MINT else SUB,true)
            line(it.label,b.x+139,b.y+57,28,533,INK,true)
            line(duration(it.seconds),b.x+139,b.y+100,24,270,SUB)
            if(selected) c.icon(Icon.PLAY,b.r-52,b.y+91,28,MINT)
            hit("part:${it.index}",b,selected){ui.part(it.index-1)}
        }
        endList(meta.parts.size)
    }
    private fun intro() {
        val meta=p.meta ?: return
        line(meta.video.title,50,177,32,1141,INK,true)
        val list=lines(meta.intro,29,1318)
        val step=11
        p.introLines=list.size
        pager(133,list.size,step,prev={p.number--;ui.host.redraw()},next={p.number++;ui.host.redraw()})
        glass(Box(48,216,1440,600),28)
        if(p.scrollY<0)list.drop(p.number*step).take(step).forEachIndexed { i,s ->line(s,100,294+i*48,29,1320,INK) }
        else {
            beginList()
            rows(list,257){i,s->line(s,100,294+i*48,29,1320,INK)}
            endList(list.size)
        }
    }
    private fun comments() {
        line(p.meta?.video?.title.orEmpty(),51,176,32,1146,INK,true)
        pager(134)
        if (p.error.isNotEmpty() && p.replies.isEmpty()) {errorView();return}
        if (p.replies.isEmpty()) {
            if(p.waiting) center("加载评论中…",768,467,34,1100,SUB)
            else empty(Icon.COMMENT,"还没有评论","返回详情继续观看。","返回详情"){ui.back()}
        }
        beginList()
        rows(p.replies,215) { i,it ->
            val y=215+i*207
            glass(Box(48,y,1440,189),24)
            line(it.author,88,y+52,27,857,MINT,true)
            line(count(it.likes)+" 赞",1241,y+53,23,196,SUB)
            lines(it.text,25,1341,n=3).forEachIndexed { j,t ->line(t,88,y+96+j*35,25,1338) }
        }
        endList(p.replies.size)
    }
    private fun shortcut(key:String,b:Box,icon:Icon,title:String,desc:String,primary:Boolean=false,fn:()->Unit) {
        glass(b,27)
        
        c.icon(icon,b.x+62,b.cy,34,-1)
        line(title,b.x+124,b.cy-2,30,b.w-190,INK,true)
        line(desc,b.x+124,b.cy+37,23,b.w-180,SUB)
        c.icon(Icon.NEXT,b.r-49,b.cy,29,SUB)
        hit(key,b,primary,fn)
    }
    private fun profile() {
        val b=Box(48,132,1440,174)
        c.gradient(b,32,0xff244964.toInt(),0xff173147.toInt(),true)
        c.edge(b,32,LINE,1.5f)
        avatar(m?.avatar.orEmpty(),Box(91,162,114,114))
        line(m?.name ?: "访客",241,212,41,797,INK,true)
        line(if(m==null) "本机片单和播放进度可直接使用" else "已登录哔哩哔哩   ·   UID ${m.id}",242,262,25,837,SUB)
        if (m==null) button("signIn",Box(1154,182,276,75),"扫码登录",Icon.ACCOUNT,filled=true,size=28){ui.signIn()}
        else button("signOut",Box(1177,182,250,75),"退出账号",Icon.EXIT,size=26){ui.confirm("logout")}
        val by=ui.shelf.history.firstOrNull()
        shortcut("history",Box(48,334,709,140),Icon.HISTORY,"观看历史",by?.title ?: "找回最近播放的影片",true){ui.go(HISTORY)}
        shortcut("saved",Box(778,334,710,140),Icon.STAR,"我的收藏","本机 ${ui.shelf.saved.size} 部   ·   B 站收藏夹"){ui.go(SAVED)}
        shortcut("queue",Box(48,494,709,140),Icon.SAVED,"稍后看","本机 ${ui.shelf.later.size} 部   ·   B 站稍后看"){ui.go(LATER)}
        shortcut("files",Box(778,494,710,140),Icon.LOCAL,"本地片库","已选 ${ui.host.files().count{it.id!="demo"}} 部   ·   打开其他视频"){ui.go(LOCAL)}
        shortcut("preferences",Box(48,654,709,140),Icon.SLIDERS,"播放设置","ZipDepth、银幕与瞳距"){ui.go(SETTINGS)}
        shortcut("about",Box(778,654,710,140),Icon.PLAY,"关于 PiliVR","操作指南   ·   版本 0.5.1"){ui.go(ABOUT)}
    }

    private fun meters(value:Int)=String.format(Locale.ROOT,"%.1f m",value/10f)
    private fun depthReference(b:Box,value:Int) {
        // A small, deterministic reference illustration. It avoids decoding a
        // bitmap while dragging and makes the selected spatial separation clear.
        c.gradient(b,18,0xff27576a.toInt(),0xff091923.toInt())
        c.fill(Box(b.x,b.y+b.h*3/5,b.w,b.h*2/5),12,0xff102f38.toInt())
        c.path(floatArrayOf(
            b.x.toFloat(),(b.y+b.h*.63f),
            (b.x+b.w*.18f),(b.y+b.h*.43f),
            (b.x+b.w*.34f),(b.y+b.h*.58f),
            (b.x+b.w*.52f),(b.y+b.h*.36f),
            (b.x+b.w*.70f),(b.y+b.h*.55f),
            (b.r.toFloat()),(b.y+b.h*.44f)),0x7cc9f7ff,2.2f)
        val cx=b.x+b.w/2
        val cy=b.y+b.h*.53f
        val lift=(value-100)*.28f
        c.fill(Box((cx-16-lift).toInt(),(cy-20).toInt(),32,32),16,0xfff2c49b.toInt())
        c.fill(Box((cx-28-lift).toInt(),(cy+10).toInt(),56,42),18,0xffe79372.toInt())
        c.fill(Box((cx-68).toInt(),(b.y+b.h*.69f).toInt(),136,20),10,0xff5ad6c1.toInt())
        c.text("远景",b.x+16f,b.y+27f,18,0xc8e6f7ff.toInt(),false)
        c.text("人物",b.x+16f,b.y+b.h-16f,18,0xffffdfc4.toInt(),false)
        c.text("前景",b.r-58f,b.y+b.h-16f,18,0xff9dfff0.toInt(),false)
        c.text("空间分离 ${value}%",b.cx-74f,b.y+b.h-16f,17,0xd9ffffff.toInt(),true)
        c.edge(b,18,0x55ffffff,1.2f)
    }

    private fun settings() {
        val area=Box(48,139,753,672)
        glass(area,32)
        line("实时 3D",87,209,36,366,INK,true)
        line("ZipDepth",539,207,28,198,MINT,true)
        c.fill(Box(87,240,674,2),1,LINE)
        line("估深分辨率",88,296,28,396,INK,true)
        listOf(320,384,512).forEachIndexed { i,n ->
            val active=o.depth==n
            val h=when (n) {320->192;384->224;else->288}
            button("depth:$n",Box(86+i*230,324,214,78),"$n × $h",on=active,primary=active,size=26,filled=active){ui.host.act(Action.QUALITY,n)}
        }
        line("立体强度",88,465,28,348,INK,true)
        levels.forEachIndexed { i,name ->
            button("level:$i",Box(86+i*173,494,157,75),name,on=o.level==i,size=25,filled=o.level==i){ui.host.act(Action.LEVEL,i)}
        }
        line("网络视频首选画质",88,632,28,605,INK,true)
        listOf(0,32,64,80).forEachIndexed { i,qn ->
            val selected=ui.shelf.preference==qn
            button("quality:$qn",Box(86+i*173,659,157,69),qualityName(qn),on=selected,size=25,filled=selected){ui.quality(qn)}
        }
        line("实际片源画质取决于账号权限和视频本身。",89,779,23,656,SUB)
        val hz=if(o.hz>0) "${o.hz} Hz" else "读取中"
        val baseline=if(o.baseline>0) "%.1f mm".format(Locale.ROOT,o.baseline/10f) else "跟随系统"
        shortcut("display",Box(826,139,662,143),Icon.SCREEN,"银幕与分辨率","单眼 ${o.eye}    ·    ${meters(o.width)}    ·    距离 ${meters(o.distance)}"){ui.host.act(Action.DISPLAY)}
        shortcut("ipd",Box(826,299,662,143),Icon.EYE,"瞳距与辅助标定","虚拟眼距   ·   $baseline"){ui.host.act(Action.IPD)}
        shortcut("align",Box(826,459,662,143),Icon.AIM,"重新居中","面向正前方，也可长按 PICO 键重置视野"){ui.host.act(Action.CENTER)}
        glass(Box(826,621,662,390))
        line("插帧",857,664,26,102,INK,true)
        button("interpolate",Box(1040,631,206,61),if(o.interpolate)"开启" else "关闭",
            on=o.interpolate,primary=o.interpolate,filled=o.interpolate,size=24){ui.host.act(Action.INTERPOLATE)}
        line("OpenXR 实际刷新率",857,708,25,372,SUB)
        line(hz,1266,712,31,210,MINT,true)
        line("3D 明显程度",857,767,25,190,INK,true)
        val rail=Box(1040,758,386,18)
        c.fill(rail,9,0x42ffffff)
        val progress=((rail.w-18)*(o.spaceDepth-75)/60f).toInt().coerceIn(0,rail.w-18)
        c.fill(Box(rail.x+9,rail.y+4,progress,10),5,0xff9dfff0.toInt())
        val knobX=rail.x+9+progress
        c.fill(Box(knobX-13,rail.cy-13,26,26),13,0xffffffff.toInt())
        center("${o.spaceDepth}%",1238,798,23,120,PALE,true)
        center(if(o.spaceDepth<90)"收敛" else if(o.spaceDepth<108)"标准" else if(o.spaceDepth<123)"明显" else "强烈",1375,798,21,110,SUB,false)
        hit("spaceDepth",Box(1028,736,430,66)) { ui.host.act(Action.SPACE_DEPTH,o.spaceDepth) }
        depthReference(Box(1040,820,386,82),o.spaceDepth)
        if (o.current.isNotEmpty()) {
            if (o.audio) button("audio",Box(851,932,185,60),"切换音轨",size=22){ui.host.act(Action.AUDIO)}
            button("restart",Box(1048,932,189,60),"从头播放",size=22){ui.host.act(Action.RESTART)}
            button("resume",Box(1251,932,207,60),"返回播放",size=22,filled=true){ui.host.act(Action.RESUME)}
        } else {
            button("about",Box(855,932,277,60),"操作指南",Icon.LIST,size=23){ui.go(ABOUT)}
            button("exit",Box(1151,932,306,60),"退出播放器",Icon.EXIT,size=23){ui.confirm("exit")}
        }
    }
    private fun account() {
        val panel=Box(48,151,1440,641)
        c.smoke(panel,42)
        line("用手机扫码登录",119,282,46,705,INK,true)
        val list=listOf("控制中心 → 投屏 → 投至浏览器","电脑打开投屏地址，点击「建立投屏」","在头显允许投屏，用哔哩哔哩扫码确认")
        for ((i,s) in list.withIndex()) {
            val y=390+i*75
            c.fill(Box(120,y-33,46,46),23,0x19ffffff)
            center((i+1).toString(),143,y,25,38,MINT,true)
            line(s,187,y+1,28,647,INK)
        }
        line("仅投到自己的屏幕，登录后记得结束投屏。",121,628,24,725,SUB)
        button("guest",Box(118,681,278,68),"继续浏览",Icon.BACK,size=25){ui.back()}
        val qr=p.qr
        val b=Box(898,222,424,424)
        if(qr!=null) {
            c.code(qr.link,b)
            hit("enlargeQR",b,true){ui.confirm("qrZoom")}
            val state=if (p.status==LoginStatus.SCANNED) "已扫码，请在手机上确认" else "点击放大二维码"
            center(state,b.cx,707,29,601,MINT,true)
        } else {
            glass(b,36)
            c.icon(Icon.ACCOUNT,b.cx,b.y+112,99,MINT)
            val expired=p.status==LoginStatus.EXPIRED
            val authorized=p.status==LoginStatus.SUCCESS
            val label=when {
                p.waiting -> if(authorized) "正在确认账号…" else "正在生成…"
                authorized -> "等待账号同步"
                p.error.isNotEmpty() -> "需要重新扫码"
                expired -> "二维码已过期"
                else -> "哔哩哔哩"
            }
            center(label,b.cx,if(authorized)404 else 449,31,379,INK,true)
            if (!p.waiting && authorized) {
                button("recheck",Box(b.x+58,433,308,76),"重新确认",primary=true,filled=true,size=28){ui.verifyAgain()}
                button("createQR",Box(b.x+58,522,308,71),"重新扫码",size=25){ui.code()}
            } else if(!p.waiting) button("createQR",Box(b.x+58,500,308,76),
                if(expired||p.error.isNotEmpty()) "重新生成" else "生成二维码",primary=true,filled=true,size=28){ui.code()}
            center(p.error.ifBlank { if(authorized)"无需再次扫码" else "无需在头显上输入密码" },b.cx,706,26,660,INK)
        }
    }
    private fun about() {
        glass(Box(48,144,1440,663),34)
        emblem(110,220)
        line("0.5.1",357,233,29,204,SUB)
        line("PICO 4 Ultra     ·     OpenXR     ·     ZipDepth",742,231,28,705,MINT,true)
        c.fill(Box(107,275,1320,2),1,LINE)
        val help=listOf("扳机 / 按下摇杆" to "指向并点击。点画面显隐控制栏，按住列表拖动",
            "拨动摇杆" to "上下滚动列表，或移动选项焦点。左右手相同",
            "A / X　·　B / Y" to "确认当前选项　·　逐级返回",
            "移动和远近" to "拖底部横条，前后移动手臂，或按住抓握键前后推摇杆",
            "调整大小" to "拖动窗口四角。播放时先点画面显示控制栏",
            "菜单 / PICO 键" to "菜单键打开设置，长按 PICO 键重置视野")
        help.forEachIndexed { i,t ->
            line(t.first,111,338+i*64,27,320,PALE,true)
            line(t.second,456,338+i*64,27,925,SUB)
        }
        button("exit",Box(1102,695,315,75),"退出播放器",Icon.EXIT,size=27){ui.confirm("exit")}
        line("片单和搜索记录仅存于本机。账号列表只读。",111,747,24,946,SUB)
    }

    private fun modal() {
        hits.clear()
        c.clearLenses()
        c.fill(frame,56,0xa505111a.toInt())
        if (p.dialog=="qrZoom" && p.qr!=null) {
            val tile=Box(427,50,682,682)
            c.fill(frame,56,0xf509131e.toInt())
            c.code(p.qr!!.link,tile)
            hit("shrinkQR",tile,true){ui.back()}
            circle("cancel",1400,56,Icon.CLOSE){ui.back()}
            center(if (p.status==LoginStatus.SCANNED) "已扫码，请在手机上确认" else "用哔哩哔哩扫一扫  ·  点二维码缩小",
                768,803,30,1200,INK,true)
            return
        }
        if (p.dialog=="topics") {
            val panel=Box(208,206,1120,452)
            c.gradient(panel,40,0xff2b485e.toInt(),0xff102233.toInt())
            c.edge(panel,40,0x66e4f8ff,1.8f)
            line("选择感兴趣的主题",275,306,39,785,INK,true)
            circle("cancel",1200,248,Icon.CLOSE){ui.back()}
            Portal.topics.forEachIndexed { i,t ->
                val active=p.query==t
                button("topic:$i",Box(272+253*(i%4),364+(i/4)*112,234,88),
                    t.ifEmpty {"为你推荐"},on=active,primary=active,size=30,filled=active) {ui.topic(t)}
            }
            return
        }
        val b=Box(385,264,766,336)
        c.gradient(b,38,0xff294357.toInt(),0xff122335.toInt())
        c.edge(b,38,0x70e1f5ff,1.7f)
        val labels=when(p.dialog) {
            "history" -> "清除本机观看历史？" to "B 站账号中的历史会保留。"
            "terms" -> "清空最近搜索？" to "只会清除这台头显上的搜索记录。"
            "logout" -> "退出当前账号？" to "这台头显的本机片单和播放记录会保留。"
            "exit" -> "退出 PiliVR？" to "已播放的进度会保存到本机。"
            else -> "正在准备播放…" to "正在获取可用的视频和音频轨道"
        }
        center(labels.first,768,360,38,701,INK,true)
        center(labels.second,768,421,26,708,SUB)
        if (ui.resolving) button("cancel",Box(629,473,278,74),"取消",primary=true){ui.back()}
        else {
            button("cancel",Box(462,473,291,74),"取消",primary=true){ui.back()}
            button("accept",Box(781,473,291,74),"确认",filled=true){ui.accept()}
        }
    }
    fun draw():List<Hit> {
        c.backdrop(frame)
        header()
        if (p.route!=HOME) c.fill(Box(45,109,1446,1),0,LINE)
        when (p.route) {
            HOME -> home()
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
        if (p.error.isNotEmpty() && ui.total(p)>0 && p.route!=ACCOUNT && p.route!=DETAIL) {
            button("retry",Box(478,744,580,74),"加载失败，点击重试",Icon.RELOAD,filled=true){ui.retry()}
        }
        if (ui.resolving || p.dialog.isNotEmpty()) modal()
        if (ui.message.isNotEmpty()) {
            val w=(c.measure(ui.message,26,true)+96).toInt().coerceIn(360,1356)
            val b=Box(768-w/2,748,w,76)
            c.fill(b,38,0xf4081b24.toInt())
            c.edge(b,38,0x6ea2f5e3,1.6f)
            center(ui.message,768,796,26,w-26,MINT,true)
        }
        hits.firstOrNull { it.key==p.focus }?.let {
            // Joystick focus is a small underline, not a second selected option.
            c.fill(Box(it.box.cx-17,it.box.b-4,34,3),2,0xc0ffffff.toInt())
        }
        c.edge(frame,56,0x88c1dceb.toInt(),2.4f)
        c.edge(frame.inset(3),53,0x14ffffff,3f)
        c.fill(Box(680,full.h-23,176,6),3,0x90ffffff.toInt())
        return hits
    }
}


