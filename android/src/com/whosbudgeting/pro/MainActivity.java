package com.whosbudgeting.pro;

import android.app.Activity;
import android.content.ActivityNotFoundException;
import android.content.Intent;
import android.content.pm.ActivityInfo;
import android.net.Uri;
import android.os.Bundle;
import android.webkit.CookieManager;
import android.webkit.JavascriptInterface;
import android.webkit.ValueCallback;
import android.webkit.WebChromeClient;
import android.webkit.WebResourceRequest;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.Toast;

import android.webkit.WebResourceResponse;

import java.io.InputStream;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;

/**
 * Who's Budgeting Pro for Android: the whole app lives inside the APK (assets/www) and is
 * served from the phone itself, full screen. Nothing is downloaded, ever: the app has no
 * internet permission. A new version of the app means installing a new APK.
 * Files are served at https://appassets.androidplatform.net/ (an address Android reserves for
 * exactly this), so the app gets a normal secure origin for its storage and its security rules.
 */
public class MainActivity extends Activity {
    static final String HOST = "appassets.androidplatform.net";
    static final String HOME = "https://" + HOST + "/";
    static final int PICK_FILE = 1, SAVE_FILE = 2;

    WebView web;
    ValueCallback<Uri[]> fileCallback;
    String pendingText;

    @Override
    protected void onCreate(Bundle saved) {
        super.onCreate(saved);
        // phones stay upright; tablets (600dp and wider) turn freely and get the two-column layout
        boolean tablet = getResources().getConfiguration().smallestScreenWidthDp >= 600;
        setRequestedOrientation(tablet ? ActivityInfo.SCREEN_ORIENTATION_FULL_USER
                                       : ActivityInfo.SCREEN_ORIENTATION_PORTRAIT);

        web = new WebView(this);
        web.setBackgroundColor(0xFF0B0B0B);
        web.setOverScrollMode(WebView.OVER_SCROLL_NEVER);
        setContentView(web);

        WebSettings s = web.getSettings();
        s.setJavaScriptEnabled(true);
        s.setDomStorageEnabled(true);          // the app keeps everything in localStorage
        s.setDatabaseEnabled(true);
        s.setAllowFileAccess(false);
        s.setAllowContentAccess(true);        // picked transfer files arrive as content:// links; only the app's own files ever load
        s.setAllowFileAccessFromFileURLs(false);
        s.setAllowUniversalAccessFromFileURLs(false);
        s.setMixedContentMode(WebSettings.MIXED_CONTENT_NEVER_ALLOW);
        s.setGeolocationEnabled(false);
        s.setSupportZoom(false);
        s.setMediaPlaybackRequiresUserGesture(true);
        s.setUserAgentString(s.getUserAgentString() + " WhosBudgetingApp/1.0");

        web.addJavascriptInterface(new Bridge(), "AndroidApp");
        web.setWebViewClient(new WebViewClient() {
            @Override
            public boolean shouldOverrideUrlLoading(WebView view, WebResourceRequest request) {
                Uri u = request.getUrl();
                String path = u.getPath() == null ? "" : u.getPath();
                if ("https".equals(u.getScheme()) && HOST.equals(u.getHost())) return false;   // the app itself
                // only ordinary web and mail links leave the app; odd schemes (intent:, file:, javascript:) are ignored
                String scheme = u.getScheme() == null ? "" : u.getScheme().toLowerCase();
                if (scheme.equals("https") || scheme.equals("http") || scheme.equals("mailto")) {
                    try { startActivity(new Intent(Intent.ACTION_VIEW, u).addCategory(Intent.CATEGORY_BROWSABLE)); }
                    catch (ActivityNotFoundException ignored) {}
                }
                return true;
            }

            /** Every request is answered from the APK; anything that isn't one of the app's own files gets a 404. */
            @Override
            public WebResourceResponse shouldInterceptRequest(WebView view, WebResourceRequest request) {
                Uri u = request.getUrl();
                if (!"https".equals(u.getScheme()) || !HOST.equals(u.getHost())) return blocked();
                String path = u.getPath() == null ? "/" : u.getPath();
                if (path.endsWith("/")) path += "index.html";
                if (path.contains("..") || path.contains("\\")) return blocked();
                try {
                    InputStream in = getAssets().open("www" + path);
                    WebResourceResponse r = new WebResourceResponse(mime(path), mime(path).startsWith("text/") || path.endsWith(".js") || path.endsWith(".json") || path.endsWith(".webmanifest") ? "utf-8" : null, in);
                    java.util.Map<String, String> h = new java.util.HashMap<String, String>();
                    h.put("Cache-Control", "no-store"); h.put("X-Content-Type-Options", "nosniff");
                    r.setResponseHeaders(h);
                    return r;
                } catch (java.io.IOException e) {
                    return blocked();
                }
            }
        });
        web.setWebChromeClient(new WebChromeClient() {
            @Override
            public boolean onShowFileChooser(WebView view, ValueCallback<Uri[]> callback, FileChooserParams params) {
                if (fileCallback != null) fileCallback.onReceiveValue(null);
                fileCallback = callback;
                // transfer and backup files: any file type, since .json files often have no proper type on Android
                Intent i = new Intent(Intent.ACTION_GET_CONTENT);
                i.addCategory(Intent.CATEGORY_OPENABLE);
                i.setType("*/*");
                try { startActivityForResult(Intent.createChooser(i, "Choose a file"), PICK_FILE); }
                catch (ActivityNotFoundException e) { fileCallback = null; return false; }
                return true;
            }
        });

        // the app's own files never register a service worker here (app.js skips it on this address)
        if (saved != null) web.restoreState(saved);
        else web.loadUrl(HOME);
    }

    static WebResourceResponse blocked() {
        WebResourceResponse r = new WebResourceResponse("text/plain", "utf-8", new java.io.ByteArrayInputStream(new byte[0]));
        r.setStatusCodeAndReasonPhrase(404, "Not Found");
        return r;
    }

    static String mime(String p) {
        if (p.endsWith(".html")) return "text/html";
        if (p.endsWith(".js")) return "application/javascript";
        if (p.endsWith(".css")) return "text/css";
        if (p.endsWith(".json")) return "application/json";
        if (p.endsWith(".webmanifest")) return "application/manifest+json";
        if (p.endsWith(".png")) return "image/png";
        if (p.endsWith(".ico")) return "image/x-icon";
        if (p.endsWith(".woff2")) return "font/woff2";
        if (p.endsWith(".svg")) return "image/svg+xml";
        return "application/octet-stream";
    }

    /** Called from the web app: "Make transfer file" and "Save backup" let you choose where to save. */
    class Bridge {
        @JavascriptInterface
        public void saveFile(final String name, final String text) {
            runOnUiThread(new Runnable() { @Override public void run() {
                pendingText = text;
                Intent i = new Intent(Intent.ACTION_CREATE_DOCUMENT);
                i.addCategory(Intent.CATEGORY_OPENABLE);
                i.setType("application/json");
                i.putExtra(Intent.EXTRA_TITLE, name);
                try { startActivityForResult(i, SAVE_FILE); }
                catch (ActivityNotFoundException e) { Toast.makeText(MainActivity.this, "No app to save files with.", Toast.LENGTH_LONG).show(); }
            }});
        }
    }

    @Override
    protected void onActivityResult(int request, int result, Intent data) {
        super.onActivityResult(request, result, data);
        Uri uri = (result == RESULT_OK && data != null) ? data.getData() : null;
        if (request == PICK_FILE && fileCallback != null) {
            fileCallback.onReceiveValue(uri != null ? new Uri[]{uri} : null);
            fileCallback = null;
        } else if (request == SAVE_FILE) {
            if (uri != null && pendingText != null) {
                try (OutputStream out = getContentResolver().openOutputStream(uri)) {
                    out.write(pendingText.getBytes(StandardCharsets.UTF_8));
                    Toast.makeText(this, "Saved.", Toast.LENGTH_SHORT).show();
                } catch (Exception e) {
                    Toast.makeText(this, "Couldn't save the file.", Toast.LENGTH_LONG).show();
                }
            }
            pendingText = null;
        }
    }

    /** Back closes what's open first (a window, a menu, the date picker), then goes back to Budget, then leaves. */
    @Override
    public void onBackPressed() {
        web.evaluateJavascript("(window.androidBack && window.androidBack()) ? '1' : '0'", new ValueCallback<String>() {
            @Override public void onReceiveValue(String v) {
                if (!"\"1\"".equals(v)) {
                    if (web.canGoBack()) web.goBack();
                    else finish();
                }
            }
        });
    }

    @Override protected void onSaveInstanceState(Bundle out) { super.onSaveInstanceState(out); web.saveState(out); }
    @Override protected void onResume() { super.onResume(); web.onResume(); }
    @Override protected void onPause() { web.onPause(); CookieManager.getInstance().flush(); super.onPause(); }
    @Override protected void onDestroy() { web.destroy(); super.onDestroy(); }
}
