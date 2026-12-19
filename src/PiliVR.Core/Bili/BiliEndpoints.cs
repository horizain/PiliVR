namespace PiliVR.Core.Bili
{
    /// <summary>Endpoints used by the first MVP slice. Paths match PiliPlus' lib/http/api.dart.</summary>
    public static class BiliEndpoints
    {
        public const string ApiBase = "https://api.bilibili.com";

        public const string Nav = ApiBase + "/x/web-interface/nav";
        public const string VideoView = ApiBase + "/x/web-interface/view";
        public const string PlayUrl = ApiBase + "/x/player/wbi/playurl";
        public const string SearchType = ApiBase + "/x/web-interface/wbi/search/type";
        public const string Popular = ApiBase + "/x/web-interface/popular";
    }
}
