package dev.pilivr.zipplayer

import java.io.File
import java.io.IOException
import java.net.URI
import java.security.MessageDigest
import java.util.Locale
import java.util.concurrent.atomic.AtomicInteger

/** Remote covers only. The caller coalesces simultaneous requests for the same URL. */
internal class CoverCache(private val dir: File, private val fetch: (String) -> ByteArray = Web::image) {
    private val writes = AtomicInteger()

    fun <T : Any> load(ref: String, decode: (ByteArray) -> T?): T? {
        val url = Web.poster(ref).ifEmpty { return null }
        val digest = MessageDigest.getInstance("SHA-256").digest(ref.toByteArray())
        val cached = File(dir, digest.joinToString("") { "%02x".format(Locale.ROOT, it.toInt() and 255) } + ".img")
        if (cached.isFile) {
            val image = try {
                if (cached.length() in 1L..6_000_000L) decode(cached.readBytes()) else null
            } catch (_: IOException) { null }
            if (image != null) {
                cached.setLastModified(System.currentTimeMillis())
                return image
            }
            cached.delete()
        }

        // Some CDNs reject resizing or return an error document with HTTP 200.
        val host = URI(url).host.lowercase(Locale.ROOT)
        val resize = (host == "hdslb.com" || host.endsWith(".hdslb.com")) &&
            '@' !in url && '?' !in url && '#' !in url
        fun download(source: String): T? {
            val bytes = fetch(source)
            val image = decode(bytes) ?: return null
            if (bytes.size in 1..6_000_000) store(cached, bytes)
            return image
        }
        if (resize) {
            try {
                download("$url@480w_270h_1c.webp")?.let { return it }
            } catch (_: Problem) { /* Try the original cover. */ }
        }
        return download(url)
    }

    private fun store(file: File, bytes: ByteArray) {
        try {
            if (!dir.isDirectory && !dir.mkdirs() && !dir.isDirectory) return
            val tmp = File.createTempFile("cover-", ".tmp", dir)
            try {
                tmp.writeBytes(bytes)
                if (tmp.renameTo(file) && writes.incrementAndGet() % 50 == 0) prune()
            } finally {
                tmp.delete()
            }
        } catch (_: IOException) { /* A full cache must not discard a decoded image. */ }
    }

    @Synchronized private fun prune() {
        val files = dir.listFiles()?.filter { it.isFile && it.extension == "img" } ?: return
        if (files.size > 400) files.sortedBy { it.lastModified() }.take(files.size - 320).forEach { it.delete() }
    }
}
