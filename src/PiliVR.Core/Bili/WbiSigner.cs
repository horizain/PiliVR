using System;
using System.Collections.Generic;
using System.Linq;
using System.Security.Cryptography;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading.Tasks;

namespace PiliVR.Core.Bili
{
    /// <summary>
    /// Bilibili WBI signing. Direct port of PiliPlus'
    /// lib/utils/wbi_sign.dart (mixin key fetch from /x/web-interface/nav,
    /// key caching per day, wts + w_rid md5).
    /// </summary>
    public sealed class WbiSigner
    {
        private static readonly int[] MixinKeyEncTab =
        {
            46, 47, 18, 2, 53, 8, 23, 32, 15, 50, 10, 31, 58, 3, 45, 35,
            27, 43, 5, 49, 33, 9, 42, 19, 29, 28, 14, 39, 12, 38, 41, 13,
        };

        private static readonly Regex ChrFilter = new Regex("[!'()*]", RegexOptions.Compiled);

        private readonly BiliClient _client;
        private string _mixinKey;
        private DateTime _cachedDay = DateTime.MinValue;
        private Task<string> _pending;

        public WbiSigner(BiliClient client)
        {
            _client = client ?? throw new ArgumentNullException(nameof(client));
        }

        public static string GetMixinKey(string orig)
        {
            var sb = new StringBuilder(MixinKeyEncTab.Length);
            foreach (var i in MixinKeyEncTab)
            {
                if (i < orig.Length) sb.Append(orig[i]);
            }
            return sb.ToString();
        }

        public static string FileNameWithoutExt(string url)
        {
            var p = url.Substring(url.LastIndexOf('/') + 1);
            var dot = p.LastIndexOf('.');
            return dot > 0 ? p.Substring(0, dot) : p;
        }

        public async Task<string> GetMixinKeyAsync()
        {
            if (_mixinKey != null && _cachedDay == DateTime.Now.Date) return _mixinKey;
            if (_pending == null) _pending = FetchAsync();
            var pending = _pending;
            try
            {
                return await pending.ConfigureAwait(false);
            }
            finally
            {
                // A transient nav failure must not poison this signer for the
                // rest of the process. Keep a replacement task if another
                // caller installed one while this request was completing.
                if (ReferenceEquals(_pending, pending)) _pending = null;
            }
        }

        private async Task<string> FetchAsync()
        {
            var j = await _client.GetJsonAsync(BiliEndpoints.Nav).ConfigureAwait(false);
            var img = (string)j.SelectToken("data.wbi_img.img_url");
            var sub = (string)j.SelectToken("data.wbi_img.sub_url");
            if (string.IsNullOrEmpty(img) || string.IsNullOrEmpty(sub))
                throw new BiliApiException(-1, "Cannot get wbi_img keys from nav API");

            var key = GetMixinKey(FileNameWithoutExt(img) + FileNameWithoutExt(sub));
            _mixinKey = key;
            _cachedDay = DateTime.Now.Date;
            return key;
        }

        public async Task<Dictionary<string, string>> SignAsync(IDictionary<string, string> query)
        {
            var key = await GetMixinKeyAsync().ConfigureAwait(false);

            var p = new SortedDictionary<string, string>(StringComparer.Ordinal);
            if (query != null)
            {
                foreach (var kv in query) p[kv.Key] = kv.Value ?? string.Empty;
            }
            p["wts"] = DateTimeOffset.UtcNow.ToUnixTimeSeconds().ToString();

            var queryStr = string.Join("&", p.Select(kv =>
                Uri.EscapeDataString(kv.Key) + "=" +
                Uri.EscapeDataString(ChrFilter.Replace(kv.Value, string.Empty))));

            p["w_rid"] = Md5Hex(queryStr + key);

            return new Dictionary<string, string>(p);
        }

        public static string Md5Hex(string input)
        {
            using (var md5 = MD5.Create())
            {
                var bytes = md5.ComputeHash(Encoding.UTF8.GetBytes(input));
                var sb = new StringBuilder(32);
                foreach (var b in bytes) sb.Append(b.ToString("x2"));
                return sb.ToString();
            }
        }
    }
}
