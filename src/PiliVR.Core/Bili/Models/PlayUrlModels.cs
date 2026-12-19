using System.Collections.Generic;
using Newtonsoft.Json;

namespace PiliVR.Core.Bili.Models
{
    public sealed class SupportFormat
    {
        [JsonProperty("quality")] public int Quality { get; set; }
        [JsonProperty("format")] public string Format { get; set; }
        [JsonProperty("new_description")] public string NewDescription { get; set; }
        [JsonProperty("display_desc")] public string DisplayDesc { get; set; }
        [JsonProperty("superscript")] public string Superscript { get; set; }
        [JsonProperty("codecs")] public List<string> Codecs { get; set; }
    }

    /// <summary>One DASH video or audio stream from playurl.</summary>
    public sealed class DashStream
    {
        /// <summary>Video: quality number (qn, e.g. 80 = 1080P). Audio: audio quality id.</summary>
        [JsonProperty("id")] public int Id { get; set; }
        [JsonProperty("baseUrl")] public string BaseUrl { get; set; }
        [JsonProperty("backupUrl")] public List<string> BackupUrl { get; set; }
        [JsonProperty("bandwidth")] public long Bandwidth { get; set; }
        [JsonProperty("mimeType")] public string MimeType { get; set; }
        [JsonProperty("codecs")] public string Codecs { get; set; }
        [JsonProperty("width")] public int Width { get; set; }
        [JsonProperty("height")] public int Height { get; set; }
        [JsonProperty("frameRate")] public double? FrameRate { get; set; } // audio streams often have null
        [JsonProperty("codecid")] public int CodecId { get; set; }
    }

    public sealed class DashData
    {
        [JsonProperty("duration")] public long Duration { get; set; }
        [JsonProperty("video")] public List<DashStream> Video { get; set; }
        [JsonProperty("audio")] public List<DashStream> Audio { get; set; }
    }

    public sealed class DurlData
    {
        [JsonProperty("order")] public int Order { get; set; }
        [JsonProperty("length")] public long Length { get; set; }
        [JsonProperty("size")] public long Size { get; set; }
        [JsonProperty("url")] public string Url { get; set; }
        [JsonProperty("backup_url")] public List<string> BackupUrl { get; set; }
    }

    /// <summary>Subset of /x/player/wbi/playurl "data".</summary>
    public sealed class PlayUrlData
    {
        [JsonProperty("quality")] public int Quality { get; set; }
        [JsonProperty("format")] public string Format { get; set; }
        [JsonProperty("timelength")] public long TimeLength { get; set; }
        [JsonProperty("accept_quality")] public List<int> AcceptQuality { get; set; }
        [JsonProperty("accept_description")] public List<string> AcceptDescription { get; set; }
        [JsonProperty("support_formats")] public List<SupportFormat> SupportFormats { get; set; }
        [JsonProperty("dash")] public DashData Dash { get; set; }
        [JsonProperty("durl")] public List<DurlData> Durl { get; set; }
        [JsonProperty("video_codecid")] public int VideoCodecId { get; set; }
    }

    /// <summary>A concrete (video, audio) pair picked for the player.</summary>
    public sealed class SelectedStream
    {
        public DashStream Video { get; set; }
        public DashStream Audio { get; set; }
        public string VideoUrl => Video?.BaseUrl;
        public string AudioUrl => Audio?.BaseUrl;
        public int Qn => Video?.Id ?? 0;
    }
}
