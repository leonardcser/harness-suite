#!/bin/bash
set -euo pipefail

CDN="https://releases.fx.sh"

# Writes a folder with each run of slashes as one slash and no trailing slash,
# but / stays, so folders that are the same compare and print the same. On
# Linux and macOS a leading // means /, which pwd does not say.
clean_dir() {
  local dir="$1"
  while :; do
    case "$dir" in
      *//*) dir="${dir%%//*}/${dir#*//}" ;;
      *) break ;;
    esac
  done
  [ "${#dir}" -gt 1 ] && dir="${dir%/}"
  printf '%s' "$dir"
}

# A clean environment, such as env -i or a container, may have no HOME. Then
# no path is under home and no startup file is in it.
HOME_DIR="$(clean_dir "${HOME:-}")"
BIN_DIR="${FX_INSTALL_DIR:-}"

err() { printf '\033[1;31merror: %s\033[0m\n' "$*" >&2; exit 1; }

SHIMMER_PID=""
shimmer_start() {
  local label="$1"
  local len=${#label}
  local base=243 peak=255 radius=8 pad=8 gap=6
  local pos=$(( -pad ))
  local max_pos=$(( len + pad + gap ))

  (
    while true; do
      local out="\r\033[K"
      for (( i=0; i<len; i++ )); do
        local d=$(( pos > i ? pos - i : i - pos ))
        local shade=$base
        if (( d < radius )); then
          local t_num=$(( radius - d ))
          local range=$(( peak - base ))
          shade=$(( base + (range * t_num * t_num) / (radius * radius) ))
          (( shade > peak )) && shade=$peak
        fi
        out+="\033[38;5;${shade}m${label:$i:1}"
      done
      out+="\033[0m"
      printf "%b" "$out" >&2

      pos=$(( pos + 1 ))
      (( pos > max_pos )) && pos=$(( -pad ))
      sleep 0.05
    done
  ) &
  SHIMMER_PID=$!
}

shimmer_stop() {
  if [ -n "$SHIMMER_PID" ]; then
    kill "$SHIMMER_PID" 2>/dev/null || true
    wait "$SHIMMER_PID" 2>/dev/null || true
    SHIMMER_PID=""
    printf '\r\033[K' >&2
  fi
}

detect_platform() {
  local os arch

  case "$(uname -s)" in
    Linux*)  os="linux" ;;
    Darwin*) os="macos" ;;
    *)       err "unsupported OS: $(uname -s)" ;;
  esac

  case "$(uname -m)" in
    x86_64|amd64)  arch="x86_64" ;;
    arm64|aarch64) arch="aarch64" ;;
    *)             err "unsupported architecture: $(uname -m)" ;;
  esac

  echo "${os}-${arch}"
}

get_latest_version() {
  local url="${CDN}/latest.txt"
  if command -v curl &>/dev/null; then
    curl -fsSL "$url" | tr -d '[:space:]'
  elif command -v wget &>/dev/null; then
    wget -qO- "$url" | tr -d '[:space:]'
  else
    err "curl or wget required"
  fi
}

download() {
  local url="$1" dest="$2"
  if command -v curl &>/dev/null; then
    curl -fsSL "$url" -o "$dest"
  elif command -v wget &>/dev/null; then
    wget -qO "$dest" "$url"
  fi
}

TMP_DIR=""
cleanup() {
  shimmer_stop
  [ -n "$TMP_DIR" ] && rm -rf -- "$TMP_DIR"
}
trap cleanup EXIT

is_interactive() { [ -t 0 ] && [ -t 2 ]; }

on_path() {
  local entry rest="$PATH:"
  while [ -n "$rest" ]; do
    entry="${rest%%:*}"
    rest="${rest#*:}"
    [ "$(clean_dir "$entry")" = "$1" ] && return 0
  done
  return 1
}

# Joins a folder and a name with one slash, also when the folder is /.
join_path() {
  if [ "$1" = "/" ]; then
    printf '/%s' "$2"
  else
    printf '%s/%s' "$1" "$2"
  fi
}

under_home() {
  [ -n "$HOME_DIR" ] && case "$1" in "$HOME_DIR"/*) true ;; *) false ;; esac
}

# Shows a path under HOME as ~/..., for messages only.
tilde() {
  if under_home "$1"; then
    printf '~%s' "${1#"$HOME_DIR"}"
  else
    printf '%s' "$1"
  fi
}

# Writes the directory as the inside of a double-quoted string for the shell
# kind, posix or fish, with a leading $HOME kept as $HOME. sed, not bash
# pattern substitution, because bash versions read backslashes and & in a
# replacement differently, and macOS ships bash 3.2.
quoted_dir() {
  local dir="$1" kind="$2" prefix="" specials='\\"$`'
  if under_home "$dir"; then
    prefix="\$HOME"
    dir="${dir#"$HOME_DIR"}"
  fi
  [ "$kind" = "fish" ] && specials='\\"$'
  printf '%s%s' "$prefix" "$(printf '%s' "$dir" | sed "s/[$specials]/\\\\&/g")"
}

path_command() {
  local dir="$1" shell_name="$2"
  if [ "$shell_name" = "fish" ]; then
    printf 'set -gx PATH "%s" %s' "$(quoted_dir "$dir" fish)" "\$PATH"
  else
    printf 'export PATH="%s:%s"' "$(quoted_dir "$dir" posix)" "\$PATH"
  fi
}

# The file that new terminals of the shell read, or nothing for a shell this
# installer does not know or for a file in a HOME that is not set. macOS
# Terminal starts bash as a login shell, which reads the first of
# .bash_profile, .bash_login, and .profile; Linux terminals start it as a
# non-login shell, which reads .bashrc.
startup_file() {
  local shell_name="$1" os="$2" name zsh_dir config_dir=""
  zsh_dir="$(clean_dir "${ZDOTDIR:-$HOME_DIR}")"
  if [ -n "${XDG_CONFIG_HOME:-}" ]; then
    config_dir="$(clean_dir "$XDG_CONFIG_HOME")"
  elif [ -n "$HOME_DIR" ]; then
    config_dir="$(join_path "$HOME_DIR" .config)"
  fi
  case "$shell_name" in
    zsh) [ -n "$zsh_dir" ] && join_path "$zsh_dir" .zshrc ;;
    bash)
      [ -n "$HOME_DIR" ] || return 0
      if [ "$os" = "macos" ]; then
        for name in .bash_profile .bash_login .profile; do
          if [ -f "$(join_path "$HOME_DIR" "$name")" ]; then
            join_path "$HOME_DIR" "$name"
            return
          fi
        done
        join_path "$HOME_DIR" .bash_profile
      else
        join_path "$HOME_DIR" .bashrc
      fi
      ;;
    fish) [ -n "$config_dir" ] && join_path "$config_dir" fish/config.fish ;;
  esac
  return 0
}

# A file that holds this line, or names the directory as a whole PATH entry,
# as the lines of older installers and most hand-written lines do, already
# puts it on PATH. A whole entry has a delimiter of sh, zsh, or fish, or the
# edge of the line, on each side, so /opt does not match /opt/homebrew/bin.
# The line stays as it is, because a folder name may hold a delimiter too.
names_dir() {
  local file="$1" dir="$2" command="$3" line delimiters=$'\t\r ();=:"\''
  [ -f "$file" ] || return 1
  while IFS= read -r line || [ -n "$line" ]; do
    case " $line " in
      *"$command"* | *[$delimiters]"$dir"[$delimiters]* | *[$delimiters]"$dir/"[$delimiters]*)
        return 0
        ;;
    esac
  done 2>/dev/null < "$file"
  return 1
}

append_command() {
  local file="$1" command="$2" parent="${1%/*}"
  mkdir -p -- "${parent:-/}" 2>/dev/null || return 1
  { printf '\n# fx CLI\n%s\n' "$command"; } 2>/dev/null >> "$file"
}

# Tells the person how to run fx when BIN_DIR is not on PATH: which startup
# file now adds it, and the exact command for the terminal they are in, since
# a piped installer cannot change its parent shell.
explain_path() {
  local os="$1" shell_name file command dir_shown file_shown
  shell_name="${SHELL:-/bin/sh}"
  shell_name="${shell_name##*/}"
  file="$(startup_file "$shell_name" "$os")"
  command="$(path_command "$BIN_DIR" "$shell_name")"
  dir_shown="$(tilde "$BIN_DIR")"

  if [ -z "$file" ]; then
    printf '%s is not on PATH\n' "$dir_shown" >&2
  else
    file_shown="$(tilde "$file")"
    if names_dir "$file" "$BIN_DIR" "$command"; then
      printf '%s already adds %s to PATH; new terminals will find fx\n' "$file_shown" "$dir_shown" >&2
    elif append_command "$file" "$command"; then
      printf 'added %s to PATH in %s; new terminals will find fx\n' "$dir_shown" "$file_shown" >&2
    else
      printf 'could not change %s; to keep fx on PATH, add the line below to it\n' "$file_shown" >&2
    fi
  fi

  printf 'to use fx in this terminal, run:\n  %s\n' "$command" >&2
  if [ -z "$file" ]; then
    printf "to keep it, add that line to your shell's startup file\n" >&2
  fi
}

main() {
  local platform version archive_url target

  if [ -z "$BIN_DIR" ]; then
    [ -n "$HOME_DIR" ] || err "HOME is not set; set HOME, or FX_INSTALL_DIR to the folder for fx"
    BIN_DIR="$(join_path "$HOME_DIR" .local/bin)"
  fi

  platform="$(detect_platform)"

  if [ -n "${1:-}" ]; then
    version="$1"
  else
    version="$(get_latest_version)"
  fi

  if [ -z "$version" ]; then
    err "could not determine latest version"
  fi

  if is_interactive; then
    shimmer_start "installing..."
  fi

  archive_url="${CDN}/${version}/fx-${platform}.tar.gz"

  TMP_DIR="$(mktemp -d)"

  download "$archive_url" "$TMP_DIR/fx.tar.gz"

  tar -xzf "$TMP_DIR/fx.tar.gz" -C "$TMP_DIR"

  # cd reads a lone - as $OLDPWD, so a relative folder gets a ./ prefix.
  case "$BIN_DIR" in
    /*) ;;
    *) BIN_DIR="./$BIN_DIR" ;;
  esac
  mkdir -p -- "$BIN_DIR"
  BIN_DIR="$(clean_dir "$(CDPATH='' cd -- "$BIN_DIR" && pwd)")"
  target="$(join_path "$BIN_DIR" fx)"
  mv -- "$TMP_DIR/fx" "$target"
  chmod +x "$target"

  if is_interactive; then
    shimmer_stop
  fi

  local display_version="${version#v}"
  printf "installed fx %s\n" "$display_version" >&2

  if ! on_path "$BIN_DIR"; then
    explain_path "${platform%%-*}"
  fi

  if ! is_interactive; then
    echo "$target"
  fi
}

main "$@"
