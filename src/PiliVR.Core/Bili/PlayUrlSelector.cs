using System.Collections.Generic;
using System.Linq;
using PiliVR.Core.Bili.Models;

namespace PiliVR.Core.Bili
{
    /// <summary>
    /// Picks a (video, audio) DASH pair for the player.
    /// Ported idea from PiliPlus' findVideoByQa()/updatePlayer():
    /// prefer the requested qn, then a codec the decoders actually support.
    /// </summary>
    public static class PlayUrlSelector
    {
        private static readonly string[] CodecPreference = { "avc1", "hev1", "av01" };

        public static SelectedStream Select(PlayUrlData data, int preferredQn = 0)
        {
            if (data?.Dash?.Video == null || data.Dash.Video.Count == 0) return null;

            var videos = data.Dash.Video;
            var eligible = preferredQn > 0
                ? videos.Where(v => v.Id <= preferredQn).ToList()
                : videos.ToList();
            if (eligible.Count == 0) eligible = videos.ToList();

            var qn = eligible.Max(v => v.Id);
            var atQn = eligible.Where(v => v.Id == qn).ToList();

            DashStream video = null;
            foreach (var codec in CodecPreference)
            {
                video = atQn.FirstOrDefault(v => v.Codecs != null && v.Codecs.StartsWith(codec));
                if (video != null) break;
            }
            if (video == null) video = atQn[0];

            var audios = data.Dash.Audio ?? new List<DashStream>();
            var preferredAudio = audios.Where(a => a.Codecs != null &&
                (a.Codecs.StartsWith("mp4a", System.StringComparison.OrdinalIgnoreCase) ||
                 a.Codecs.StartsWith("opus", System.StringComparison.OrdinalIgnoreCase) ||
                 a.Codecs.StartsWith("flac", System.StringComparison.OrdinalIgnoreCase))).ToList();
            var audio = (preferredAudio.Count > 0 ? preferredAudio : audios)
                .OrderByDescending(a => a.Bandwidth).FirstOrDefault();

            return new SelectedStream { Video = video, Audio = audio };
        }

        public static string QualityName(int qn)
        {
            switch (qn)
            {
                case 127: return "8K";
                case 126: return "杜比视界";
                case 125: return "HDR 1080P";
                case 120: return "4K";
                case 116: return "1080P60";
                case 112: return "1080P+";
                case 80: return "1080P";
                case 74: return "720P60";
                case 64: return "720P";
                case 32: return "480P";
                case 16: return "360P";
                default: return "qn" + qn;
            }
        }
    }
}
