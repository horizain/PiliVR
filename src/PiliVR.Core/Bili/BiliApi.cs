using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.RegularExpressions;
using System.Threading;
using System.Threading.Tasks;
using Newtonsoft.Json.Linq;
using PiliVR.Core.Bili.Models;

namespace PiliVR.Core.Bili
{
    /// <summary>
    /// Business layer ported from PiliPlus for the new app's MVP screens:
    /// view (video detail), playurl (DASH), search (video), popular (home fallback).
    /// </summary>
    public sealed class BiliApi
    {
        private readonly BiliClient _client;
        private readonly WbiSigner _signer;

        public BiliApi(BiliClient client)
        {
            _client = client ?? throw new ArgumentNullException(nameof(client));
            _signer = new WbiSigner(client);
        }

        public BiliClient Client => _client;
        public WbiSigner Signer => _signer;

        public async Task<VideoViewData> GetVideoViewAsync(string bvid, CancellationToken ct = default(CancellationToken))
        {
            var query = new Dictionary<string, string> { { "bvid", bvid } };
            var j = await _client.GetJsonAsync(BiliEndpoints.VideoView, query, ct).ConfigureAwait(false);
            EnsureOk(j, "view");
            return j["data"].ToObject<VideoViewData>();
        }

        public async Task<PlayUrlData> GetPlayUrlAsync(
            string bvid, long cid, int qn = 80, bool tryLook = true, bool fourk = true,
            CancellationToken ct = default(CancellationToken))
        {
            var q = new Dictionary<string, string>
            {
                { "bvid", bvid },
                { "cid", cid.ToString() },
                { "qn", qn.ToString() },
                { "fnval", "4048" }, // DASH, all formats (same as PiliPlus videoUrl)
                { "fnver", "0" },
                { "fourk", fourk ? "1" : "0" },
            };
            if (tryLook) q["try_look"] = "1"; // PiliPlus: 免登录查看 1080p

            var signed = await _signer.SignAsync(q).ConfigureAwait(false);
            var j = await _client.GetJsonAsync(BiliEndpoints.PlayUrl, signed, ct).ConfigureAwait(false);
            EnsureOk(j, "playurl");
            return j["data"].ToObject<PlayUrlData>();
        }

        public async Task<SearchVideoData> SearchVideoAsync(
            string keyword, int page = 1, int pageSize = 20,
            CancellationToken ct = default(CancellationToken))
        {
            var q = new Dictionary<string, string>
            {
                { "search_type", "video" },
                { "keyword", keyword },
                { "page", page.ToString() },
                { "page_size", pageSize.ToString() },
                { "platform", "pc" },
                { "web_location", "1430654" },
            };
            var signed = await _signer.SignAsync(q).ConfigureAwait(false);
            var j = await _client.GetJsonAsync(BiliEndpoints.SearchType, signed, ct).ConfigureAwait(false);
            EnsureOk(j, "search");

            var data = j["data"]?.ToObject<SearchVideoData>() ?? new SearchVideoData();
            if (data.Result != null)
            {
                foreach (var it in data.Result) it.Title = CleanTitle(it.Title);
            }
            return data;
        }

        public async Task<PopularData> GetPopularAsync(
            int page = 1, int pageSize = 20, CancellationToken ct = default(CancellationToken))
        {
            var q = new Dictionary<string, string>
            {
                { "pn", page.ToString() },
                { "ps", pageSize.ToString() },
            };
            var j = await _client.GetJsonAsync(BiliEndpoints.Popular, q, ct).ConfigureAwait(false);
            EnsureOk(j, "popular");
            return j["data"]?.ToObject<PopularData>() ?? new PopularData();
        }

        private static void EnsureOk(JObject j, string what)
        {
            var code = j.Value<int?>("code") ?? -1;
            if (code != 0)
            {
                throw new BiliApiException(code, what + ": " + j.Value<string>("message"));
            }
        }

        public static string CleanTitle(string s)
        {
            if (string.IsNullOrEmpty(s)) return s;
            var noTags = Regex.Replace(s, "<.*?>", string.Empty);
            return System.Net.WebUtility.HtmlDecode(noTags);
        }
    }
}
