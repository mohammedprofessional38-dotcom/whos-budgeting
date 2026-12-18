"""Build and sign the Android APK for Who's Budgeting Pro.

Run:  python android/build.py            (from the app folder, or anywhere)
Needs the tools in <your home folder>\\android-build (Java 17, Android 34 platform, build-tools 34.0.0)
and the signing key in android/signing/ (never uploaded: see .gitignore).
The web app is copied inside the APK, so rebuild after every change to it.\nWrites the finished APK to download/whos-budgeting-pro.apk, which GitHub Pages serves.
Bump versionCode and versionName in AndroidManifest.xml for every new APK.
"""
import os, re, shutil, subprocess, sys, zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
APP = HERE.parent
TOOLS = Path.home() / "android-build"
JDK = TOOLS / "jdk" / "bin"
BT = TOOLS / "sdk" / "build-tools" / "34.0.0"
JAR = TOOLS / "sdk" / "platforms" / "android-34" / "android.jar"
OUT = HERE / "build"
FINAL = APP / "download" / "whos-budgeting-pro.apk"
KEYSTORE = HERE / "signing" / "whos-budgeting-pro.keystore"
PASSFILE = HERE / "signing" / "keystore-password.txt"

env = dict(os.environ, JAVA_HOME=str(JDK.parent), PATH=str(JDK) + os.pathsep + os.environ["PATH"])

def run(*args):
    args = [str(a) for a in args]
    r = subprocess.run(args, env=env, capture_output=True, text=True, shell=args[0].endswith(".bat"))
    if r.returncode:
        sys.exit(f"FAILED: {' '.join(args[:2])}\n{r.stdout}\n{r.stderr}")
    return r.stdout

shutil.rmtree(OUT, ignore_errors=True)
(OUT / "gen").mkdir(parents=True); (OUT / "classes").mkdir()

# 1. the web app goes inside the APK (assets/www): only the files it needs, never the signing key or notes
WWW = OUT / "assets" / "www"
for f in ["index.html", "app.js", "theme.js", "model.json", "manifest.webmanifest"]:
    (WWW / f).parent.mkdir(parents=True, exist_ok=True); shutil.copy(APP / f, WWW / f)
for d in ["icons", "fonts"]:
    shutil.copytree(APP / d, WWW / d)

# 2. resources and manifest
run(BT / "aapt2.exe", "compile", "--dir", HERE / "res", "-o", OUT / "res.zip")
run(BT / "aapt2.exe", "link", "-o", OUT / "base.apk", "-I", JAR, "--manifest", HERE / "AndroidManifest.xml",
    "-A", OUT / "assets", "--java", OUT / "gen", OUT / "res.zip", "--auto-add-overlay")

# 3. Java code -> classes -> dex
sources = [str(p) for p in (HERE / "src").rglob("*.java")] + [str(p) for p in (OUT / "gen").rglob("*.java")]
run(JDK / "javac.exe", "-source", "8", "-target", "8", "-bootclasspath", JAR, "-classpath", JAR,
    "-encoding", "UTF-8", "-nowarn", "-Xlint:-options", "-d", OUT / "classes", *sources)
run(JDK / "jar.exe", "cf", OUT / "classes.jar", "-C", OUT / "classes", ".")
run(BT / "d8.bat", "--release", "--min-api", "24", "--lib", JAR, "--output", OUT, OUT / "classes.jar")

# 4. put the code into the package, align it, sign it
shutil.copy(OUT / "base.apk", OUT / "unsigned.apk")
with zipfile.ZipFile(OUT / "unsigned.apk", "a", zipfile.ZIP_DEFLATED) as z:
    z.write(OUT / "classes.dex", "classes.dex")
run(BT / "zipalign.exe", "-p", "-f", "4", OUT / "unsigned.apk", OUT / "aligned.apk")
pw = PASSFILE.read_text().strip()
FINAL.parent.mkdir(exist_ok=True)
run(BT / "apksigner.bat", "sign", "--ks", KEYSTORE, "--ks-key-alias", "wbpro", "--ks-pass", f"pass:{pw}",
    "--key-pass", f"pass:{pw}", "--v4-signing-enabled", "false", "--out", FINAL, OUT / "aligned.apk")
print(run(BT / "apksigner.bat", "verify", "--verbose", FINAL).splitlines()[:4])
m = re.search(r'versionName="([^"]+)"', (HERE / "AndroidManifest.xml").read_text())
print(f"built {FINAL}  ({FINAL.stat().st_size // 1024} KB, version {m.group(1)})")
