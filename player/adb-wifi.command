#!/bin/zsh
set -eu
cd "${0:A:h}"
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/Library/Android/sdk/platform-tools:$PATH"
unset ANDROID_SERIAL
exec python3 install.py --skip-install --remember-wifi
