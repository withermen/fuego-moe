using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Net.Http;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using System.Threading;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Interop;
using System.Windows.Media;
using System.Windows.Threading;
using Microsoft.Win32;

namespace FuegoApp;

public partial class MainWindow : Window
{
    private const string BaseUrl = "http://127.0.0.1:8010";
    private readonly HttpClient _http = new() { Timeout = TimeSpan.FromMinutes(10) };
    private readonly DispatcherTimer _statusTimer = new() { Interval = TimeSpan.FromSeconds(2) };
    private readonly List<Dictionary<string, string>> _chatHistory = new();
    private readonly List<ChatSessionRec> _savedChats = new();
    private readonly List<CodeSessionRec> _savedCodes = new();
    private string? _activeChatId;
    private Process? _backendProc;
    private Process? _openCodeProc;
    private bool _streamingChat;
    private bool _isLoadedUi;

    private record ChatSessionRec(string Id, string Title, List<Dictionary<string, string>> Messages);
    private record CodeSessionRec(string Id, string Folder, string Prompt, string Output);

    private static string HistoryDir => Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Fuego");

    [DllImport("dwmapi.dll")]
    private static extern int DwmSetWindowAttribute(IntPtr hwnd, int attr, ref int attrValue, int attrSize);

    protected override void OnSourceInitialized(EventArgs e)
    {
        base.OnSourceInitialized(e);
        try
        {
            var hwnd = new WindowInteropHelper(this).Handle;
            int dark = 1;
            DwmSetWindowAttribute(hwnd, 20, ref dark, sizeof(int));
        }
        catch { }
    }

    public MainWindow()
    {
        InitializeComponent();
        _isLoadedUi = true;
        LoadHistories();
        Loaded += async (_, _) =>
        {
            await EnsureBackendAsync();
            _statusTimer.Tick += async (_, _) => await RefreshStatusAsync();
            _statusTimer.Start();
            await RefreshStatusAsync();
        };
        Closing += (_, _) =>
        {
            try { _statusTimer.Stop(); } catch { }
            try { if (_openCodeProc is { HasExited: false }) _openCodeProc.Kill(true); } catch { }
            try { if (_backendProc is { HasExited: false }) _backendProc.Kill(true); } catch { }
        };
    }

    private static string FindFuegoWorkspace()
    {
        string[] candidates =
        {
            @"C:\projects\flow_tts",
            AppDomain.CurrentDomain.BaseDirectory,
            Environment.CurrentDirectory
        };
        foreach (var c in candidates)
        {
            if (Directory.Exists(Path.Combine(c, "fuego", "fuego")))
                return c;
        }
        return @"C:\projects\flow_tts";
    }

    private static string FindPythonExe()
    {
        string localPy = Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
            "Programs", "Python", "Python312", "python.exe");
        if (File.Exists(localPy)) return localPy;
        return "python";
    }

    private async Task EnsureBackendAsync()
    {
        if (await IsServerAliveAsync()) return;

        StatusTitle.Text = "Motor Başlatılıyor...";
        string workDir = FindFuegoWorkspace();
        var psi = new ProcessStartInfo
        {
            FileName = FindPythonExe(),
            Arguments = "-m fuego.app_server --port 8010",
            WorkingDirectory = workDir,
            UseShellExecute = false,
            CreateNoWindow = true
        };
        psi.Environment["PYTHONPATH"] = Path.Combine(workDir, "fuego");
        try
        {
            _backendProc = Process.Start(psi);
        }
        catch (Exception ex)
        {
            StatusTitle.Text = "Python Hatası";
            MessageBox.Show($"Arka plan sunucusu başlatılamadı: {ex.Message}", "Fuego", MessageBoxButton.OK, MessageBoxImage.Error);
            return;
        }

        for (int i = 0; i < 90; i++)
        {
            if (await IsServerAliveAsync()) break;
            await Task.Delay(500);
        }
    }

    private async Task<bool> IsServerAliveAsync()
    {
        try
        {
            using var cts = new CancellationTokenSource(TimeSpan.FromSeconds(1.5));
            using var resp = await _http.GetAsync($"{BaseUrl}/api/status", cts.Token);
            return resp.IsSuccessStatusCode;
        }
        catch
        {
            return false;
        }
    }

    private async Task RefreshStatusAsync()
    {
        try
        {
            var json = await _http.GetStringAsync($"{BaseUrl}/api/status");
            using var doc = JsonDocument.Parse(json);
            var root = doc.RootElement;
            bool loaded = root.TryGetProperty("loaded", out var lEl) && lEl.GetBoolean();
            bool loading = root.TryGetProperty("loading", out var ldEl) && ldEl.GetBoolean();

            if (loaded && root.TryGetProperty("engine", out var eng) && eng.ValueKind == JsonValueKind.Object)
            {
                StatusDot.Fill = new SolidColorBrush(Color.FromRgb(52, 211, 153));
                StatusTitle.Text = "GPU Aktif (4-bit)";
                double vram = eng.GetProperty("vram_total_mb").GetDouble();
                double hit = eng.GetProperty("cache_hit_rate_pct").GetDouble();
                int cached = eng.GetProperty("cached_experts").GetInt32();
                int maxExp = eng.GetProperty("max_cached_experts").GetInt32();
                double spd = eng.GetProperty("last_tok_per_s").GetDouble();

                SidebarVram.Text = $"{vram:F1} MB";
                SidebarHits.Text = $"%{hit:F1} ({cached}/{maxExp})";
                SpeedBadge.Text = spd > 0 ? $"{spd:F1} tok/s" : "Hazır";

                SetVramText.Text = $"{vram:F1} MB";
                SetHitText.Text = $"%{hit:F1}";
                SetExpertsText.Text = $"{cached} / {maxExp}";
                SetSpeedText.Text = spd > 0 ? $"{spd:F1} tok/s" : "— tok/s";
            }
            else if (loading)
            {
                StatusDot.Fill = new SolidColorBrush(Color.FromRgb(245, 158, 11));
                StatusTitle.Text = "Model Yükleniyor...";
            }
            else
            {
                StatusDot.Fill = new SolidColorBrush(Color.FromRgb(245, 158, 11));
                StatusTitle.Text = "4-bit Diskte Hazır";
            }
        }
        catch
        {
            StatusDot.Fill = new SolidColorBrush(Color.FromRgb(239, 68, 68));
            StatusTitle.Text = "Bağlantı Bekleniyor";
        }
    }

    // Navigation & Context-Aware Sidebar
    private void SetActiveTab(string tab)
    {
        ChatView.Visibility = tab == "chat" ? Visibility.Visible : Visibility.Collapsed;
        CodeView.Visibility = tab == "code" ? Visibility.Visible : Visibility.Collapsed;
        SettingsView.Visibility = tab == "settings" ? Visibility.Visible : Visibility.Collapsed;

        SidebarChatPanel.Visibility = tab == "chat" ? Visibility.Visible : Visibility.Collapsed;
        SidebarCodePanel.Visibility = tab == "code" ? Visibility.Visible : Visibility.Collapsed;
        SidebarSettingsPanel.Visibility = tab == "settings" ? Visibility.Visible : Visibility.Collapsed;

        var activeBg = new SolidColorBrush(Color.FromRgb(36, 41, 56));
        var activeFg = Brushes.White;
        var idleBg = Brushes.Transparent;
        var idleFg = new SolidColorBrush(Color.FromRgb(136, 146, 168));

        NavChatBtn.Background = tab == "chat" ? activeBg : idleBg;
        NavChatBtn.Foreground = tab == "chat" ? activeFg : idleFg;
        NavCodeBtn.Background = tab == "code" ? activeBg : idleBg;
        NavCodeBtn.Foreground = tab == "code" ? activeFg : idleFg;
        NavSettingsBtn.Background = tab == "settings" ? activeBg : idleBg;
        NavSettingsBtn.Foreground = tab == "settings" ? activeFg : idleFg;
    }

    private void LoadHistories()
    {
        try
        {
            Directory.CreateDirectory(HistoryDir);
            string chatPath = Path.Combine(HistoryDir, "chat_history.json");
            if (File.Exists(chatPath))
            {
                var items = JsonSerializer.Deserialize<List<ChatSessionRec>>(File.ReadAllText(chatPath));
                if (items != null) _savedChats.AddRange(items);
            }
            string codePath = Path.Combine(HistoryDir, "code_history.json");
            if (File.Exists(codePath))
            {
                var items = JsonSerializer.Deserialize<List<CodeSessionRec>>(File.ReadAllText(codePath));
                if (items != null) _savedCodes.AddRange(items);
            }
        }
        catch { }
        RenderChatHistorySidebar();
        RenderCodeHistorySidebar();
    }

    private void SaveChatSession()
    {
        if (_chatHistory.Count == 0) return;
        string title = "Yeni Sohbet";
        foreach (var m in _chatHistory)
            if (m.GetValueOrDefault("role") == "user") { title = m.GetValueOrDefault("content", "Sohbet"); break; }
        if (title.Length > 34) title = title[..34] + "...";
        _activeChatId ??= "c_" + DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
        int idx = _savedChats.FindIndex(x => x.Id == _activeChatId);
        var rec = new ChatSessionRec(_activeChatId, title, new List<Dictionary<string, string>>(_chatHistory));
        if (idx >= 0) _savedChats[idx] = rec; else _savedChats.Insert(0, rec);
        try { File.WriteAllText(Path.Combine(HistoryDir, "chat_history.json"), JsonSerializer.Serialize(_savedChats)); } catch { }
        RenderChatHistorySidebar();
    }

    private void SaveCodeSession(string folder, string prompt, string output)
    {
        var rec = new CodeSessionRec("k_" + DateTimeOffset.UtcNow.ToUnixTimeMilliseconds(), folder, prompt, output);
        _savedCodes.Insert(0, rec);
        if (_savedCodes.Count > 30) _savedCodes.RemoveRange(30, _savedCodes.Count - 30);
        try { File.WriteAllText(Path.Combine(HistoryDir, "code_history.json"), JsonSerializer.Serialize(_savedCodes)); } catch { }
        RenderCodeHistorySidebar();
    }

    private void RenderChatHistorySidebar()
    {
        ChatHistoryList.Children.Clear();
        if (_savedChats.Count == 0)
        {
            ChatHistoryList.Children.Add(new TextBlock { Text = "Henüz sohbet yok", FontSize = 12, Foreground = new SolidColorBrush(Color.FromRgb(100, 116, 139)), Margin = new Thickness(6, 4, 0, 0) });
            return;
        }
        foreach (var s in _savedChats)
        {
            var btn = new Button
            {
                Content = s.Title,
                Style = (Style)FindResource("HistoryItemBtn"),
                Background = s.Id == _activeChatId ? new SolidColorBrush(Color.FromRgb(27, 31, 44)) : Brushes.Transparent,
                Margin = new Thickness(0, 0, 0, 3)
            };
            btn.Click += (_, _) =>
            {
                _activeChatId = s.Id;
                _chatHistory.Clear();
                _chatHistory.AddRange(s.Messages);
                MessagesPanel.Children.Clear();
                WelcomeBanner.Visibility = Visibility.Collapsed;
                foreach (var m in _chatHistory)
                {
                    bool isUser = m.GetValueOrDefault("role") == "user";
                    AddChatBubble(isUser, out var host);
                    if (isUser) host.Children.Add(new TextBlock { Text = m.GetValueOrDefault("content", ""), TextWrapping = TextWrapping.Wrap, Foreground = Brushes.White, FontSize = 13.5 });
                    else RenderAssistantContent(host, m.GetValueOrDefault("content", ""));
                }
                RenderChatHistorySidebar();
            };
            ChatHistoryList.Children.Add(btn);
        }
    }

    private void RenderCodeHistorySidebar()
    {
        CodeHistoryList.Children.Clear();
        if (_savedCodes.Count == 0)
        {
            CodeHistoryList.Children.Add(new TextBlock { Text = "Henüz kod oturumu yok", FontSize = 12, Foreground = new SolidColorBrush(Color.FromRgb(100, 116, 139)), Margin = new Thickness(6, 4, 0, 0) });
            return;
        }
        foreach (var c in _savedCodes)
        {
            string label = $"{Path.GetFileName(c.Folder.TrimEnd('\\'))}: {(c.Prompt.Length > 24 ? c.Prompt[..24] + "..." : c.Prompt)}";
            var btn = new Button { Content = label, Style = (Style)FindResource("HistoryItemBtn"), Margin = new Thickness(0, 0, 0, 3) };
            btn.Click += (_, _) =>
            {
                CodeFolderBox.Text = c.Folder;
                CodeWelcomeBanner.Visibility = Visibility.Collapsed;
                CodeMessagesPanel.Children.Clear();
                AddCodeBubble(true, out var uh);
                uh.Children.Add(new TextBlock { Text = c.Prompt, TextWrapping = TextWrapping.Wrap, Foreground = Brushes.White, FontSize = 13.5 });
                AddCodeBubble(false, out var ah);
                RenderAssistantContent(ah, c.Output);
            };
            CodeHistoryList.Children.Add(btn);
        }
    }

    private void NewChat_Click(object sender, RoutedEventArgs e)
    {
        _activeChatId = null;
        ClearChat_Click(sender, e);
        RenderChatHistorySidebar();
    }

    private void NewCodeSession_Click(object sender, RoutedEventArgs e)
    {
        CodePromptBox.Text = "";
        CodeMessagesPanel.Children.Clear();
        CodeMessagesPanel.Children.Add(CodeWelcomeBanner);
        CodeWelcomeBanner.Visibility = Visibility.Visible;
    }

    private async void QuickProfileFast_Click(object sender, RoutedEventArgs e) { BonusSlider.Value = 35; ApplyLiveSettings_Click(sender, e); }
    private async void QuickProfileBalanced_Click(object sender, RoutedEventArgs e) { BonusSlider.Value = 20; ApplyLiveSettings_Click(sender, e); }
    private async void QuickProfileExact_Click(object sender, RoutedEventArgs e) { BonusSlider.Value = 0; ApplyLiveSettings_Click(sender, e); }

    private void NavChat_Click(object sender, RoutedEventArgs e) => SetActiveTab("chat");
    private void NavCode_Click(object sender, RoutedEventArgs e) => SetActiveTab("code");
    private void NavSettings_Click(object sender, RoutedEventArgs e) => SetActiveTab("settings");

    // Chat UI
    private void ClearChat_Click(object sender, RoutedEventArgs e)
    {
        _chatHistory.Clear();
        MessagesPanel.Children.Clear();
        MessagesPanel.Children.Add(WelcomeBanner);
        WelcomeBanner.Visibility = Visibility.Visible;
    }

    private async void ChipPrompt_Click(object sender, RoutedEventArgs e)
    {
        if (sender is Button b && b.Content is string prompt)
            await SendChatMessageAsync(prompt);
    }

    private async void SendChat_Click(object sender, RoutedEventArgs e) => await SendChatMessageAsync(null);

    private async void ChatInputBox_KeyDown(object sender, KeyEventArgs e)
    {
        if (e.Key == Key.Enter && !Keyboard.Modifiers.HasFlag(ModifierKeys.Shift))
        {
            e.Handled = true;
            await SendChatMessageAsync(null);
        }
    }

    private Border AddChatBubble(bool isUser, out StackPanel contentHost)
    {
        WelcomeBanner.Visibility = Visibility.Collapsed;
        contentHost = new StackPanel();
        var border = new Border
        {
            Background = new SolidColorBrush(isUser ? Color.FromRgb(37, 65, 138) : Color.FromRgb(22, 25, 35)),
            BorderBrush = new SolidColorBrush(isUser ? Color.FromRgb(59, 98, 196) : Color.FromRgb(38, 43, 58)),
            BorderThickness = new Thickness(1),
            CornerRadius = new CornerRadius(12),
            Padding = new Thickness(16, 12, 16, 12),
            Margin = new Thickness(isUser ? 120 : 0, 0, isUser ? 0 : 80, 12),
            HorizontalAlignment = isUser ? HorizontalAlignment.Right : HorizontalAlignment.Left,
            Child = contentHost
        };
        MessagesPanel.Children.Add(border);
        ChatScroll.ScrollToEnd();
        return border;
    }

    private void RenderAssistantContent(StackPanel host, string raw)
    {
        host.Children.Clear();
        string text = raw ?? "";

        var thinkMatch = Regex.Match(text, @"<think>([\s\S]*?)(</think>|$)");
        if (thinkMatch.Success)
        {
            string thought = thinkMatch.Groups[1].Value.Trim();
            bool closed = thinkMatch.Groups[2].Value == "</think>";
            var exp = new Expander
            {
                Header = closed ? "Düşünme Süreci (Gizle/Göster)" : "Düşünüyor...",
                IsExpanded = !closed,
                Foreground = new SolidColorBrush(Color.FromRgb(148, 163, 184)),
                Margin = new Thickness(0, 0, 0, 8),
                Content = new TextBox
                {
                    Text = thought,
                    IsReadOnly = true,
                    TextWrapping = TextWrapping.Wrap,
                    Background = new SolidColorBrush(Color.FromRgb(15, 18, 26)),
                    Foreground = new SolidColorBrush(Color.FromRgb(148, 163, 184)),
                    BorderThickness = new Thickness(0),
                    Padding = new Thickness(10),
                    FontSize = 12
                }
            };
            host.Children.Add(exp);
            text = Regex.Replace(text, @"<think>[\s\S]*?(</think>|$)", "").TrimStart();
        }

        var parts = Regex.Split(text, @"```([a-zA-Z0-9_-]*)\r?\n?([\s\S]*?)(?:```|$)");
        for (int i = 0; i < parts.Length; i += 3)
        {
            if (!string.IsNullOrWhiteSpace(parts[i]))
            {
                host.Children.Add(new TextBox
                {
                    Text = parts[i].Trim(),
                    IsReadOnly = true,
                    TextWrapping = TextWrapping.Wrap,
                    Background = Brushes.Transparent,
                    Foreground = new SolidColorBrush(Color.FromRgb(241, 245, 249)),
                    BorderThickness = new Thickness(0),
                    FontSize = 13.5,
                    Margin = new Thickness(0, 2, 0, 6)
                });
            }
            if (i + 2 < parts.Length)
            {
                string lang = string.IsNullOrWhiteSpace(parts[i + 1]) ? "code" : parts[i + 1];
                string code = parts[i + 2].TrimEnd();
                var header = new DockPanel { Margin = new Thickness(0, 0, 0, 4) };
                header.Children.Add(new TextBlock { Text = lang, Foreground = new SolidColorBrush(Color.FromRgb(148, 163, 184)), FontSize = 11 });
                var copyBtn = new Button
                {
                    Content = "Kopyala",
                    Padding = new Thickness(8, 2, 8, 2),
                    FontSize = 11,
                    HorizontalAlignment = HorizontalAlignment.Right,
                    Background = new SolidColorBrush(Color.FromRgb(30, 35, 48)),
                    Foreground = Brushes.White,
                    BorderThickness = new Thickness(0),
                    Cursor = Cursors.Hand
                };
                copyBtn.Click += (_, _) =>
                {
                    Clipboard.SetText(code);
                    copyBtn.Content = "Kopyalandı";
                };
                DockPanel.SetDock(copyBtn, Dock.Right);
                header.Children.Add(copyBtn);

                var codeStack = new StackPanel();
                codeStack.Children.Add(header);
                codeStack.Children.Add(new TextBox
                {
                    Text = code,
                    IsReadOnly = true,
                    TextWrapping = TextWrapping.NoWrap,
                    HorizontalScrollBarVisibility = ScrollBarVisibility.Auto,
                    Background = Brushes.Transparent,
                    Foreground = new SolidColorBrush(Color.FromRgb(226, 232, 240)),
                    BorderThickness = new Thickness(0),
                    FontFamily = new FontFamily("Cascadia Mono, Consolas, monospace"),
                    FontSize = 12.5
                });
                host.Children.Add(new Border
                {
                    Background = new SolidColorBrush(Color.FromRgb(11, 14, 20)),
                    BorderBrush = new SolidColorBrush(Color.FromRgb(42, 48, 66)),
                    BorderThickness = new Thickness(1),
                    CornerRadius = new CornerRadius(8),
                    Padding = new Thickness(12, 8, 12, 10),
                    Margin = new Thickness(0, 4, 0, 8),
                    Child = codeStack
                });
            }
        }

        if (host.Children.Count == 0)
        {
            host.Children.Add(new TextBlock { Text = "...", Foreground = Brushes.Gray });
        }
    }

    private async Task SendChatMessageAsync(string? overrideText)
    {
        if (_streamingChat) return;
        string text = (overrideText ?? ChatInputBox.Text).Trim();
        if (string.IsNullOrEmpty(text)) return;
        if (overrideText == null) ChatInputBox.Text = "";

        _chatHistory.Add(new Dictionary<string, string> { ["role"] = "user", ["content"] = text });
        AddChatBubble(true, out var userHost);
        userHost.Children.Add(new TextBlock { Text = text, TextWrapping = TextWrapping.Wrap, Foreground = Brushes.White, FontSize = 13.5 });

        AddChatBubble(false, out var botHost);
        botHost.Children.Add(new TextBlock { Text = "Yanıt bekleniyor...", Foreground = Brushes.Gray, FontSize = 13 });

        _streamingChat = true;
        SendChatBtn.IsEnabled = false;
        try
        {
            var reqMessages = new List<Dictionary<string, string>>
            {
                new() { ["role"] = "system", ["content"] = SystemPromptBox.Text.Trim() }
            };
            reqMessages.AddRange(_chatHistory);

            var payload = JsonSerializer.Serialize(new
            {
                messages = reqMessages,
                temperature = TempSlider.Value,
                top_p = TopPSlider.Value,
                max_tokens = (int)MaxTokSlider.Value,
                tool_mode = QuickToolModeCheck.IsChecked == true,
                stream = true
            });

            using var req = new HttpRequestMessage(HttpMethod.Post, $"{BaseUrl}/v1/chat/completions")
            {
                Content = new StringContent(payload, Encoding.UTF8, "application/json")
            };
            using var resp = await _http.SendAsync(req, HttpCompletionOption.ResponseHeadersRead);
            resp.EnsureSuccessStatusCode();

            using var stream = await resp.Content.ReadAsStreamAsync();
            using var reader = new StreamReader(stream, Encoding.UTF8);

            var full = new StringBuilder();
            string? line;
            while ((line = await reader.ReadLineAsync()) != null)
            {
                if (!line.StartsWith("data: ")) continue;
                string data = line.Substring(6).Trim();
                if (data == "[DONE]") break;

                using var doc = JsonDocument.Parse(data);
                if (doc.RootElement.TryGetProperty("error", out var errEl))
                    throw new Exception(errEl.GetString());

                if (doc.RootElement.TryGetProperty("tool_event", out var te))
                {
                    string tName = te.TryGetProperty("name", out var tn) ? (tn.GetString() ?? "tool") : "tool";
                    string tSt = te.TryGetProperty("status", out var ts) ? (ts.GetString() ?? "") : "";
                    full.Append(tSt == "running" ? $"\n[Araç çalışıyor: {tName}...]\n" : $"\n[Araç tamamlandı: {tName}]\n");
                    RenderAssistantContent(botHost, full.ToString());
                    ChatScroll.ScrollToEnd();
                    continue;
                }

                if (doc.RootElement.TryGetProperty("choices", out var ch) && ch.GetArrayLength() > 0)
                {
                    var deltaObj = ch[0].GetProperty("delta");
                    if (deltaObj.TryGetProperty("content", out var cEl) && cEl.ValueKind == JsonValueKind.String)
                    {
                        full.Append(cEl.GetString());
                        RenderAssistantContent(botHost, full.ToString());
                        ChatScroll.ScrollToEnd();
                    }
                }
            }

            _chatHistory.Add(new Dictionary<string, string> { ["role"] = "assistant", ["content"] = full.ToString() });
            SaveChatSession();
            await RefreshStatusAsync();
        }
        catch (Exception ex)
        {
            botHost.Children.Clear();
            botHost.Children.Add(new TextBlock { Text = $"Hata: {ex.Message}", Foreground = new SolidColorBrush(Color.FromRgb(248, 113, 113)), TextWrapping = TextWrapping.Wrap });
        }
        finally
        {
            _streamingChat = false;
            SendChatBtn.IsEnabled = true;
        }
    }

    // OpenCode Conversational Tab
    private Border AddCodeBubble(bool isUser, out StackPanel contentHost)
    {
        CodeWelcomeBanner.Visibility = Visibility.Collapsed;
        contentHost = new StackPanel();
        var border = new Border
        {
            Background = new SolidColorBrush(isUser ? Color.FromRgb(37, 65, 138) : Color.FromRgb(20, 23, 32)),
            BorderBrush = new SolidColorBrush(isUser ? Color.FromRgb(59, 98, 196) : Color.FromRgb(38, 43, 58)),
            BorderThickness = new Thickness(1),
            CornerRadius = new CornerRadius(14),
            Padding = new Thickness(16, 12, 16, 12),
            Margin = new Thickness(isUser ? 120 : 0, 0, isUser ? 0 : 80, 12),
            HorizontalAlignment = isUser ? HorizontalAlignment.Right : HorizontalAlignment.Left,
            Child = contentHost
        };
        CodeMessagesPanel.Children.Add(border);
        CodeScroll.ScrollToEnd();
        return border;
    }

    private void AddToolPill(StackPanel host, string label)
    {
        var pill = new Border
        {
            Background = new SolidColorBrush(Color.FromRgb(24, 29, 42)),
            BorderBrush = new SolidColorBrush(Color.FromRgb(52, 62, 86)),
            BorderThickness = new Thickness(1),
            CornerRadius = new CornerRadius(8),
            Padding = new Thickness(10, 5, 10, 5),
            Margin = new Thickness(0, 0, 0, 6),
            HorizontalAlignment = HorizontalAlignment.Left,
            Child = new TextBlock { Text = label, FontSize = 12, Foreground = new SolidColorBrush(Color.FromRgb(147, 197, 253)), FontFamily = new FontFamily("Cascadia Mono, Consolas, monospace") }
        };
        host.Children.Add(pill);
    }

    private void BrowseCodeFolder_Click(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFolderDialog { Title = "OpenCode Proje Klasörünü Seçin" };
        if (dlg.ShowDialog() == true)
        {
            CodeFolderBox.Text = dlg.FolderName;
        }
    }

    private async void CodeChip_Click(object sender, RoutedEventArgs e)
    {
        if (sender is Button b && b.Content is string prompt)
            await ExecuteOpenCodeAsync(prompt);
    }

    private async void CodePromptBox_KeyDown(object sender, KeyEventArgs e)
    {
        if (e.Key == Key.Enter && !Keyboard.Modifiers.HasFlag(ModifierKeys.Shift))
        {
            e.Handled = true;
            await ExecuteOpenCodeAsync(null);
        }
    }

    private async void RunOpenCode_Click(object sender, RoutedEventArgs e) => await ExecuteOpenCodeAsync(null);

    private async Task ExecuteOpenCodeAsync(string? overridePrompt)
    {
        string dir = CodeFolderBox.Text.Trim();
        string prompt = (overridePrompt ?? CodePromptBox.Text).Trim();
        if (!Directory.Exists(dir) || string.IsNullOrEmpty(prompt))
        {
            MessageBox.Show("Geçerli bir klasör ve görev metni girin.", "Fuego Code", MessageBoxButton.OK, MessageBoxImage.Warning);
            return;
        }
        if (overridePrompt == null) CodePromptBox.Text = "";

        AddCodeBubble(true, out var userHost);
        userHost.Children.Add(new TextBlock { Text = prompt, TextWrapping = TextWrapping.Wrap, Foreground = Brushes.White, FontSize = 13.5 });

        AddCodeBubble(false, out var botHost);
        var toolStack = new StackPanel();
        var textHost = new StackPanel();
        botHost.Children.Add(toolStack);
        botHost.Children.Add(textHost);
        textHost.Children.Add(new TextBlock { Text = "OpenCode başlatılıyor...", Foreground = Brushes.Gray, FontSize = 13 });

        RunOpenCodeBtn.IsEnabled = false;
        StopOpenCodeBtn.IsEnabled = true;
        OpenCodeStatusText.Text = "OpenCode çalışıyor...";

        string exePath = Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData),
            "npm", "node_modules", "opencode-ai", "bin", "opencode.exe");
        if (!File.Exists(exePath)) exePath = "opencode";

        var opencodeCfg = JsonSerializer.Serialize(new
        {
            provider = new Dictionary<string, object>
            {
                ["fuego"] = new
                {
                    npm = "@ai-sdk/openai-compatible",
                    name = "Fuego Local 4-bit",
                    options = new { baseURL = $"{BaseUrl}/v1", apiKey = "fuego-local" },
                    models = new Dictionary<string, object>
                    {
                        ["LiquidAI/LFM2.5-24B-A2B"] = new { name = "LFM2.5-24B-A2B (4-bit)", tool_call = true }
                    }
                }
            }
        });

        var psi = new ProcessStartInfo
        {
            FileName = exePath,
            Arguments = $"run --dir \"{dir}\" -m fuego/LiquidAI/LFM2.5-24B-A2B --format json \"{prompt.Replace("\"", "\\\"")}\"",
            WorkingDirectory = dir,
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            StandardOutputEncoding = Encoding.UTF8,
            StandardErrorEncoding = Encoding.UTF8
        };
        psi.Environment["OPENCODE_CONFIG_CONTENT"] = opencodeCfg;

        var fullText = new StringBuilder();
        try
        {
            _openCodeProc = Process.Start(psi);
            if (_openCodeProc == null) throw new Exception("opencode başlatılamadı.");

            _openCodeProc.OutputDataReceived += (_, args) =>
            {
                if (string.IsNullOrWhiteSpace(args.Data)) return;
                Dispatcher.Invoke(() =>
                {
                    try
                    {
                        using var doc = JsonDocument.Parse(args.Data);
                        var root = doc.RootElement;
                        string evType = root.TryGetProperty("type", out var tEl) ? (tEl.GetString() ?? "") : "";
                        if (evType == "text" && root.TryGetProperty("part", out var pt) && pt.TryGetProperty("text", out var txtEl))
                        {
                            fullText.Append(txtEl.GetString());
                            RenderAssistantContent(textHost, fullText.ToString());
                        }
                        else if (evType == "tool_use" && root.TryGetProperty("part", out var tp))
                        {
                            string toolName = tp.TryGetProperty("tool", out var tn) ? (tn.GetString() ?? "tool") : "tool";
                            AddToolPill(toolStack, $"⚡ {toolName}");
                        }
                    }
                    catch
                    {
                        fullText.AppendLine(args.Data);
                        RenderAssistantContent(textHost, fullText.ToString());
                    }
                    CodeScroll.ScrollToEnd();
                });
            };
            _openCodeProc.ErrorDataReceived += (_, args) =>
            {
                if (string.IsNullOrWhiteSpace(args.Data)) return;
                Dispatcher.Invoke(() =>
                {
                    fullText.AppendLine(args.Data);
                    RenderAssistantContent(textHost, fullText.ToString());
                    CodeScroll.ScrollToEnd();
                });
            };
            _openCodeProc.BeginOutputReadLine();
            _openCodeProc.BeginErrorReadLine();
            await _openCodeProc.WaitForExitAsync();
            OpenCodeStatusText.Text = $"Tamamlandı (Çıkış: {_openCodeProc.ExitCode})";
            SaveCodeSession(dir, prompt, fullText.ToString());
        }
        catch (Exception ex)
        {
            textHost.Children.Clear();
            textHost.Children.Add(new TextBlock { Text = $"Hata: {ex.Message}", Foreground = new SolidColorBrush(Color.FromRgb(248, 113, 113)), TextWrapping = TextWrapping.Wrap });
            OpenCodeStatusText.Text = "Hata";
        }
        finally
        {
            RunOpenCodeBtn.IsEnabled = true;
            StopOpenCodeBtn.IsEnabled = false;
        }
    }

    private void StopOpenCode_Click(object sender, RoutedEventArgs e)
    {
        try { if (_openCodeProc is { HasExited: false }) _openCodeProc.Kill(true); } catch { }
        OpenCodeStatusText.Text = "Durduruldu";
    }

    // Settings
    private void SettingsLiveSlider_Changed(object sender, RoutedPropertyChangedEventArgs<double> e)
    {
        if (!_isLoadedUi) return;
        BonusValText.Text = (BonusSlider.Value / 100.0).ToString("F2");
        WarmupValText.Text = ((int)WarmupSlider.Value).ToString();
    }

    private void ReloadSlider_Changed(object sender, RoutedPropertyChangedEventArgs<double> e)
    {
        if (!_isLoadedUi) return;
        ExpertsValText.Text = ((int)ExpertsSlider.Value).ToString();
        RamGbValText.Text = $"{(int)RamGbSlider.Value} GB";
        SeqLenValText.Text = ((int)SeqLenSlider.Value).ToString();
        ChatContextInfo.Text = $"{(int)SeqLenSlider.Value / 1024}K Bağlam · 4-bit";
    }

    private void GenSlider_Changed(object sender, RoutedPropertyChangedEventArgs<double> e)
    {
        if (!_isLoadedUi) return;
        TempValText.Text = TempSlider.Value.ToString("F2");
        TopPValText.Text = TopPSlider.Value.ToString("F2");
        MaxTokValText.Text = ((int)MaxTokSlider.Value).ToString();
    }

    private async void ApplyLiveSettings_Click(object sender, RoutedEventArgs e)
    {
        try
        {
            var body = JsonSerializer.Serialize(new { task_bonus = (int)BonusSlider.Value, warmup_tokens = (int)WarmupSlider.Value });
            await _http.PostAsync($"{BaseUrl}/api/settings", new StringContent(body, Encoding.UTF8, "application/json"));
            await RefreshStatusAsync();
        }
        catch { }
    }

    private async void ReloadEngine_Click(object sender, RoutedEventArgs e)
    {
        StatusTitle.Text = "Yeniden Yükleniyor...";
        try
        {
            var body = JsonSerializer.Serialize(new
            {
                max_cached_experts = (int)ExpertsSlider.Value,
                max_seq_len = (int)SeqLenSlider.Value,
                max_ram_mb = (int)RamGbSlider.Value * 1024,
                task_bonus = (int)BonusSlider.Value,
                warmup_tokens = (int)WarmupSlider.Value
            });
            await _http.PostAsync($"{BaseUrl}/api/reload", new StringContent(body, Encoding.UTF8, "application/json"));
            await RefreshStatusAsync();
        }
        catch (Exception ex)
        {
            MessageBox.Show(ex.Message, "Fuego", MessageBoxButton.OK, MessageBoxImage.Error);
        }
    }

    private async void DownloadHf_Click(object sender, RoutedEventArgs e)
    {
        try
        {
            await _http.PostAsync($"{BaseUrl}/api/hf/download", new StringContent("{}", Encoding.UTF8, "application/json"));
            MessageBox.Show("Hugging Face kontrol / dönüşüm işlemi arka planda başlatıldı.", "Fuego", MessageBoxButton.OK, MessageBoxImage.Information);
        }
        catch { }
    }

    private void PresetTurkish_Click(object sender, RoutedEventArgs e) => SystemPromptBox.Text = "Sen yardımcı, net ve Türkçe konuşan bir yapay zeka asistanısın.";
    private void PresetCoder_Click(object sender, RoutedEventArgs e) => SystemPromptBox.Text = "Sen deneyimli bir yazılım mimarı ve kıdemli geliştiricisin. Temiz, güvenli ve iyi yapılandırılmış kod üret.";
    private void PresetConcise_Click(object sender, RoutedEventArgs e) => SystemPromptBox.Text = "Doğrudan konuya gir, gereksiz dolgu cümlelerinden kaçın, kısa ve net yanıtlar ver.";
}
