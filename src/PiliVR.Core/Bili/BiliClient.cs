using System;
using System.Collections.Generic;
using System.Net;
using System.Net.Http;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using Newtonsoft.Json.Linq;

namespace PiliVR.Core.Bili
{
    /// <summary>
    /// Minimal Bilibili HTTP client. Ported from PiliPlus' Dio setup
    /// (lib/http/init.dart): shared cookie jar, browser UA + Referer, gzip.
    /// No UnityEngine dependency so it can be unit tested outside Unity.
    /// </summary>
    public sealed class BiliClient : IDisposable
    {
        public const string DefaultUserAgent =
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36";

        private readonly HttpClient _http;
        private readonly HttpClientHandler _handler;
        private readonly object _cookieLock = new object();

        public string Cookie { get; private set; }
        public string UserAgent { get; set; } = DefaultUserAgent;
        public string Referer { get; set; } = "https://www.bilibili.com/";

        public BiliClient(string cookie = null)
        {
            _handler = new HttpClientHandler
            {
                UseCookies = true,
                CookieContainer = new CookieContainer(),
                AutomaticDecompression = DecompressionMethods.GZip | DecompressionMethods.Deflate,
            };
            _http = new HttpClient(_handler) { Timeout = TimeSpan.FromSeconds(20) };
            SetCookie(cookie);
        }

        /// <summary>Accepts either a raw "SESSDATA=...; bili_jct=..." header or null.</summary>
        public void SetCookie(string cookie)
        {
            lock (_cookieLock)
            {
                Cookie = cookie;
                var now = DateTime.UtcNow.AddSeconds(-1);
                foreach (var host in new[] { "www.bilibili.com", "api.bilibili.com", "passport.bilibili.com" })
                {
                    foreach (Cookie old in _handler.CookieContainer.GetCookies(new Uri("https://" + host)))
                        old.Expires = now;
                }
                if (string.IsNullOrWhiteSpace(cookie)) return;
                try
                {
                    _handler.CookieContainer.SetCookies(new Uri("https://www.bilibili.com"), cookie);
                }
                catch
                {
                    // Badly formatted cookie: keep it in Cookie property; callers may still use it.
                }
            }
        }

        public async Task<JObject> GetJsonAsync(
            string url,
            IDictionary<string, string> query = null,
            CancellationToken ct = default(CancellationToken))
        {
            using (var req = new HttpRequestMessage(HttpMethod.Get, BuildUrl(url, query)))
            {
                req.Headers.TryAddWithoutValidation("User-Agent", UserAgent);
                req.Headers.TryAddWithoutValidation("Referer", Referer);
                using (var resp = await _http.SendAsync(req, HttpCompletionOption.ResponseContentRead, ct)
                           .ConfigureAwait(false))
                {
                    var text = await resp.Content.ReadAsStringAsync().ConfigureAwait(false);
                    if (!resp.IsSuccessStatusCode)
                    {
                        throw new BiliApiException((int)resp.StatusCode,
                            "HTTP " + (int)resp.StatusCode + ": " + Truncate(text, 200));
                    }
                    try
                    {
                        return JObject.Parse(text);
                    }
                    catch (Exception e)
                    {
                        throw new BiliApiException(-1, "Bad JSON: " + e.Message);
                    }
                }
            }
        }

        public static string BuildUrl(string url, IDictionary<string, string> query)
        {
            if (query == null || query.Count == 0) return url;
            var sb = new StringBuilder(url);
            sb.Append(url.IndexOf('?') >= 0 ? '&' : '?');
            var first = true;
            foreach (var kv in query)
            {
                if (!first) sb.Append('&');
                first = false;
                sb.Append(Uri.EscapeDataString(kv.Key));
                sb.Append('=');
                sb.Append(Uri.EscapeDataString(kv.Value ?? string.Empty));
            }
            return sb.ToString();
        }

        private static string Truncate(string s, int max) =>
            s == null ? string.Empty : (s.Length <= max ? s : s.Substring(0, max));

        public void Dispose()
        {
            _http.Dispose();
            _handler.Dispose();
        }
    }
}
