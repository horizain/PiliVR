using System.Collections.Generic;
using Newtonsoft.Json;

namespace PiliVR.Core.Bili.Models
{
    public sealed class SearchVideoItem
    {
        [JsonProperty("bvid")] public string Bvid { get; set; }
        [JsonProperty("aid")] public long Aid { get; set; }
        [JsonProperty("title")] public string Title { get; set; }
        [JsonProperty("author")] public string Author { get; set; }
        [JsonProperty("mid")] public long Mid { get; set; }
        [JsonProperty("pic")] public string Pic { get; set; }
        [JsonProperty("duration")] public string Duration { get; set; }
        [JsonProperty("play")] public long Play { get; set; }
        [JsonProperty("pubdate")] public long Pubdate { get; set; }
        [JsonProperty("description")] public string Description { get; set; }
        [JsonProperty("typename")] public string Typename { get; set; }
    }

    public sealed class SearchVideoData
    {
        [JsonProperty("result")] public List<SearchVideoItem> Result { get; set; }
        [JsonProperty("numResults")] public int NumResults { get; set; }
        [JsonProperty("numPages")] public int NumPages { get; set; }
        [JsonProperty("page")] public int Page { get; set; }
    }

    public sealed class PopularVideoItem
    {
        [JsonProperty("bvid")] public string Bvid { get; set; }
        [JsonProperty("cid")] public long Cid { get; set; }
        [JsonProperty("title")] public string Title { get; set; }
        [JsonProperty("pic")] public string Pic { get; set; }
        [JsonProperty("duration")] public int Duration { get; set; }
        [JsonProperty("desc")] public string Desc { get; set; }
        [JsonProperty("pubdate")] public long Pubdate { get; set; }
        [JsonProperty("tname")] public string Tname { get; set; }
        [JsonProperty("owner")] public VideoOwner Owner { get; set; }
        [JsonProperty("stat")] public VideoStat Stat { get; set; }
    }

    public sealed class PopularData
    {
        [JsonProperty("list")] public List<PopularVideoItem> List { get; set; }
        [JsonProperty("no_more")] public bool NoMore { get; set; }
    }
}
