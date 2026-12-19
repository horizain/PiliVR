using System;

namespace PiliVR.Core.Bili
{
    public sealed class BiliApiException : Exception
    {
        public int Code { get; }

        public BiliApiException(int code, string message) : base(message)
        {
            Code = code;
        }
    }
}
