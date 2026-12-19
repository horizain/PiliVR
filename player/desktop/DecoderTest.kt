package dev.pilivr.zipplayer

/** Send addresses privately over the test child process' stdin. No URL files or shell arguments. */
object DecoderTest {
    @JvmStatic fun main(args:Array<String>) {
        val api=Bili()
        val id=if (args.getOrNull(1)=="ocean") {
            val page=Page(Route.HOME,"海洋纪录片")
            page.list.addAll(api.feed(Request(Route.RESULTS,query=page.query)).videos)
            requireNotNull(DeskHost(api).ui.hero(page)).id
        } else "BV1GJ411x7h7"
        val info=api.detail(id)
        val t=api.stream(info.video.id,info.parts[0].cid,80)
        require(t.video.isNotBlank() && t.audio.isNotBlank())
        println("Guest stream · $id · ${t.width}x${t.height} · ${t.codec} · P1 of ${info.parts.size}")
        val decoder=ProcessBuilder(args[0],"desktop/decoder.py")
            .redirectOutput(ProcessBuilder.Redirect.INHERIT)
            .redirectError(ProcessBuilder.Redirect.INHERIT).start()
        decoder.outputStream.bufferedWriter().use {
            for(s in listOf(Web.USER_AGENT,Web.REFERRER,t.video,t.audio)) {
                it.write(s);it.newLine()
            }
        }
        check(decoder.waitFor()==0) {"Desktop decode check failed"}
    }
}
