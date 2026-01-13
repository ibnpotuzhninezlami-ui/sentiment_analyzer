// main.go
// PDF Text Extractor + Groq Summarizer & Sentiment Analyzer
// Uses: github.com/ledongthuc/pdf (pure Go, lightweight)
//       Groq API for fast LLM inference
//
// Installation:
//   go mod init pdf-groq-analyzer
//   go get github.com/ledongthuc/pdf
//   go mod tidy
//
// Required env:
//   export GROQ_API_KEY=gsk_xxxxxxxxxxxxxxxxxxxxxxxxxxxx
//
// Usage:
//   go run main.go your-document.pdf

package main

import (
    "bytes"
    "encoding/json"
    "fmt"
    "io"
    "net/http"
    "os"
    "strings"

    "github.com/ledongthuc/pdf"
)

// Config application settings
type Config struct {
    GroqApiKey    string
    ApiEndpoint   string
    Model         string
    MaxTextLength int
}

// LoadConfig from environment variables
func LoadConfig() (*Config, error) {
    key := os.Getenv("GROQ_API_KEY")
    if key == "" {
        return nil, fmt.Errorf("GROQ_API_KEY environment variable is not set")
    }

    return &Config{
        GroqApiKey:    key,
        ApiEndpoint:   "https://api.groq.com/openai/v1/chat/completions",
        Model:         "llama-3.3-70b-versatile",//"moonshotai/kimi-k2-instruct-0905", // fast & strong quality
        MaxTextLength: 30000,                     // ~ safe limit
    }, nil
}

// PDFExtractor interface (for testability)
type PDFExtractor interface {
    ExtractText(filePath string) (string, error)
}

// LedongthucPDFExtractor implementation
type LedongthucPDFExtractor struct{}

// ExtractText using github.com/ledongthuc/pdf
func (e *LedongthucPDFExtractor) ExtractText(filePath string) (string, error) {
    f, r, err := pdf.Open(filePath)
    if err != nil {
        return "", fmt.Errorf("cannot open PDF: %w", err)
    }
    defer f.Close()

    var buf bytes.Buffer

    totalPages := r.NumPage()
    for page := 1; page <= totalPages; page++ {
        p := r.Page(page)
        if p.V.IsNull() {
            continue
        }

        rows, err := p.GetTextByRow()
        if err != nil {
            continue // or log if needed
        }

        for _, row := range rows {
            for _, word := range row.Content {
                buf.WriteString(word.S)
                buf.WriteString(" ") // space between words
            }
            buf.WriteString("\n") // new line after each row
        }
        buf.WriteString("\n\n---\n\n") // page separator
    }

    return buf.String(), nil
}

// CleanText - simple post-processing
func CleanText(text string) string {
    text = strings.ReplaceAll(text, "\r\n", "\n")
    text = strings.ReplaceAll(text, "\r", "\n")

    lines := strings.Split(text, "\n")
    var cleaned []string
    for _, line := range lines {
        trimmed := strings.TrimSpace(line)
        if trimmed != "" {
            cleaned = append(cleaned, trimmed)
        }
    }

    return strings.Join(cleaned, "\n")
}

func TruncateText(text string, max int) string {
    if len(text) <= max {
        return text
    }
    return text[:max]
}

// HTTPClient interface (for testing)
type HTTPClient interface {
    Do(req *http.Request) (*http.Response, error)
}

// PreparePrompt for Groq (Ukrainian output)
func PreparePrompt(text string) string {
    return fmt.Sprintf(`Ти точний асистент для аналізу документів.
Будь ласка, проаналізуй текст і дай відповідь українською мовою у такому форматі:

1. Короткий змістовний підсумок (4–8 речень)
2. Загальна тональність: позитивна / негативна / нейтральна / змішана
3. Коротке пояснення (2–4 речення), чому саме така тональність

Текст документа:
%s`, text)
}

// CallGroqAPI - send request to Groq
func CallGroqAPI(cfg *Config, client HTTPClient, text string) (string, error) {
    prompt := PreparePrompt(text)

    payload := map[string]interface{}{
        "model": cfg.Model,
        "messages": []map[string]string{
            {"role": "user", "content": prompt},
        },
        "temperature": 0.3,
        "max_tokens":  1000,
    }

    body, err := json.Marshal(payload)
    if err != nil {
        return "", err
    }

    req, err := http.NewRequest("POST", cfg.ApiEndpoint, bytes.NewReader(body))
    if err != nil {
        return "", err
    }

    req.Header.Set("Content-Type", "application/json")
    req.Header.Set("Authorization", "Bearer "+cfg.GroqApiKey)

    resp, err := client.Do(req)
    if err != nil {
        return "", err
    }
    defer resp.Body.Close()

    if resp.StatusCode != http.StatusOK {
        bodyBytes, _ := io.ReadAll(resp.Body)
        return "", fmt.Errorf("Groq API error %d: %s", resp.StatusCode, string(bodyBytes))
    }

    var result struct {
        Choices []struct {
            Message struct {
                Content string `json:"content"`
            } `json:"message"`
        } `json:"choices"`
    }

    if err := json.NewDecoder(resp.Body).Decode(&result); err != nil {
        return "", err
    }

    if len(result.Choices) == 0 {
        return "", fmt.Errorf("no content received from Groq")
    }

    return result.Choices[0].Message.Content, nil
}

func main() {
    if len(os.Args) < 2 {
        fmt.Fprintf(os.Stderr, "Usage: %s <pdf-file>\n", os.Args[0])
        os.Exit(1)
    }

    cfg, err := LoadConfig()
    if err != nil {
        fmt.Fprintf(os.Stderr, "Помилка конфігурації: %v\n", err)
        os.Exit(1)
    }

    inputFile := os.Args[1]

    extractor := &LedongthucPDFExtractor{}
    rawText, err := extractor.ExtractText(inputFile)
    if err != nil {
        fmt.Fprintf(os.Stderr, "Не вдалося витягнути текст: %v\n", err)
        os.Exit(1)
    }

    text := CleanText(rawText)
    text = TruncateText(text, cfg.MaxTextLength)

    fmt.Printf("Витягнуто ≈ %d символів. Відправляємо до Groq (дуже швидко ⚡)...\n\n", len(text))

    httpClient := &http.Client{}
    response, err := CallGroqAPI(cfg, httpClient, text)
    if err != nil {
        fmt.Fprintf(os.Stderr, "Помилка Groq API: %v\n", err)
        os.Exit(1)
    }

    fmt.Println("══════════════════════════════════════════════════════════════")
    fmt.Println("                  Аналіз від Groq (швидко!)                  ")
    fmt.Println("══════════════════════════════════════════════════════════════")
    fmt.Println(response)
    fmt.Println()
}
