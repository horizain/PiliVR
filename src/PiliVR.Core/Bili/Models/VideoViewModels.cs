using System.Collections.Generic;
using Newtonsoft.Json;

namespace PiliVR.Core.Bili.Models
{
    public sealed class VideoOwner
    {
        [JsonProperty("mid")] public long Mid { get; set; }
        [JsonProperty("name")] public string Name { get; set; }
        [JsonProperty("face")] public string Face { get; set; }
    }

    public sealed class VideoStat
    {
        [JsonProperty("view")] public long View { get; set; }
        [JsonProperty("danmaku")] public long Danmaku { get; set; }
        [JsonProperty("reply")] public long Reply { get; set; }
        [JsonProperty("favorite")] public long Favorite { get; set; }
        [JsonProperty("coin")] public long Coin { get; set; }
        [JsonProperty("share")] public long Share { get; set; }
        [JsonProperty("like")] public long Like { get; set; }
    }

    public sealed class VideoPage
    {
        [JsonProperty("cid")] public long Cid { get; set; }
        [JsonProperty("page")] public int Page { get; set; }
        [JsonProperty("part")] public string Part { get; set; }
        [JsonProperty("duration")] public int Duration { get; set; }
    }

    /// <summary>Subset of /x/web-interface/view "data" used by the new app's detail screen.</summary>
    public sealed class VideoViewData
    {
        [JsonProperty("bvid")] public string Bvid { get; set; }
        [JsonProperty("aid")] public long Aid { get; set; }
        [JsonProperty("cid")] public long Cid { get; set; }
        [JsonProperty("title")] public string Title { get; set; }
        [JsonProperty("pic")] public string Pic { get; set; }
        [JsonProperty("desc")] public string Desc { get; set; }
        [JsonProperty("duration")] public int Duration { get; set; }
        [JsonProperty("pubdate")] public long Pubdate { get; set; }
        [JsonProperty("tname")] public string Tname { get; set; }
        [JsonProperty("owner")] public VideoOwner Owner { get; set; }
        [JsonProperty("stat")] public VideoStat Stat { get; set; }
        [JsonProperty("pages")] public List<VideoPage> Pages { get; set; }
        [JsonProperty("videos")] public int Videos { get; set; }
    }
}
