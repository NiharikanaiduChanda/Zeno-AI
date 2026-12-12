
import express from "express";
import dotenv from "dotenv";
import { GoogleGenAI } from "@google/genai";
import path from "node:path";
import { fileURLToPath } from "node:url";

dotenv.config();

const app = express();
const PORT = process.env.PORT || 3000;

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

// Configuration
const MODEL = process.env.GEMINI_MODEL || "gemini-3.8-flash";

const MAX_FILES = 5;
const MAX_FILE_SIZE = 8 * 1024 * 1024;   // 8 MB per file
const MAX_TOTAL_SIZE = 10 * 1024 * 1024; // 10 MB total
const MAX_TEXT_LENGTH = 50000;

const allowedTypes = {
  "image/jpeg": "image",
  "image/png": "image",
  "image/webp": "image",
  "application/pdf": "pdf",
  "text/plain": "text",
  "text/csv": "text",
  "text/markdown": "text"
};

// Middleware
app.use(express.json({ limit: "18mb" }));
app.use(express.static(path.join(__dirname, "public")));

// Check API key
if (!process.env.GEMINI_API_KEY) {
  console.error("ERROR: GEMINI_API_KEY is missing from .env");
  process.exit(1);
}

// Gemini client
const ai = new GoogleGenAI({
  apiKey: process.env.GEMINI_API_KEY
});

// Health check
app.get("/health", (req, res) => {
  res.json({
    status: "OK",
    app: "ZENO AI",
    model: MODEL
  });
});

// Validate and decode an attachment
function decodeAttachment(file) {
  if (
    !file ||
    typeof file.name !== "string" ||
    typeof file.mimeType !== "string" ||
    typeof file.data !== "string"
  ) {
    throw new Error("Invalid attachment format.");
  }

  if (!allowedTypes[file.mimeType]) {
    throw new Error(`Unsupported file type: ${file.name}`);
  }

  // Validate Base64 format
  const base64Pattern =
    /^(?:[A-Za-z0-9+/]{4})*(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)?$/;

  if (
    !file.data ||
    !base64Pattern.test(file.data) ||
    file.data.length % 4 !== 0
  ) {
    throw new Error(`Invalid file data: ${file.name}`);
  }

  const buffer = Buffer.from(file.data, "base64");

  // Ensure the Base64 data was decoded correctly
  if (buffer.toString("base64") !== file.data) {
    throw new Error(`Invalid file encoding: ${file.name}`);
  }

  if (buffer.length === 0) {
    throw new Error(`${file.name} is empty.`);
  }

  if (buffer.length > MAX_FILE_SIZE) {
    throw new Error(`${file.name} exceeds the 8 MB file limit.`);
  }

  return {
    name: file.name.replace(/[\\/\r\n]/g, "_").slice(0, 150),
    mimeType: file.mimeType,
    type: allowedTypes[file.mimeType],
    buffer
  };
}

// Build Gemini conversation history
function buildContents(messages) {
  if (!Array.isArray(messages) || messages.length === 0) {
    throw new Error("Please send a message.");
  }

  const recentMessages = messages.slice(-12);
  const contents = [];

  for (const message of recentMessages) {
    if (
      !message ||
      !["user", "assistant"].includes(message.role) ||
      typeof message.content !== "string" ||
      !message.content.trim()
    ) {
      throw new Error("Invalid message format.");
    }

    const role = message.role === "assistant" ? "model" : "user";
    const text = message.content.trim().slice(0, 4000);

    // Merge consecutive messages with the same role
    // to avoid invalid conversation sequences.
    const previous = contents[contents.length - 1];

    if (previous && previous.role === role) {
      previous.parts[0].text += "\n\n" + text;
    } else {
      contents.push({
        role,
        parts: [{ text }]
      });
    }
  }

  // A conversation should begin with a user message.
  if (contents[0]?.role === "model") {
    contents.shift();
  }

  // The latest message must be from the user.
  if (
    contents.length === 0 ||
    contents[contents.length - 1].role !== "user"
  ) {
    throw new Error("Your latest message must be a user message.");
  }

  return contents;
}

// Chat endpoint
app.post("/chat", async (req, res) => {
  try {
    const body =
      req.body && typeof req.body === "object" ? req.body : {};

    const { messages, attachments = [] } = body;

    // Validate conversation
    const contents = buildContents(messages);

    // Validate attachments
    if (!Array.isArray(attachments) || attachments.length > MAX_FILES) {
      return res.status(400).json({
        error: "You can attach up to 5 files."
      });
    }

    let totalSize = 0;

    for (const rawFile of attachments) {
      const file = decodeAttachment(rawFile);

      totalSize += file.buffer.length;

      if (totalSize > MAX_TOTAL_SIZE) {
        return res.status(400).json({
          error: "Total attachment size must not exceed 10 MB."
        });
      }

      const lastUserMessage = contents[contents.length - 1];

      // Text files
      if (file.type === "text") {
        let text;

        try {
          text = new TextDecoder("utf-8", {
            fatal: true
          }).decode(file.buffer);
        } catch {
          return res.status(400).json({
            error: `${file.name} is not valid UTF-8 text.`
          });
        }

        if (text.includes("\u0000")) {
          return res.status(400).json({
            error: `${file.name} is not a supported text file.`
          });
        }

        lastUserMessage.parts.push({
          text:
            `\n\nAttached file: ${file.name}\n` +
            text.slice(0, MAX_TEXT_LENGTH)
        });
      } else {
        // Images and PDFs
        lastUserMessage.parts.push({
          inlineData: {
            mimeType: file.mimeType,
            data: file.buffer.toString("base64")
          }
        });

        lastUserMessage.parts.push({
          text: `Attached file: ${file.name}`
        });
      }
    }

    console.log("Received chat request.");
    console.log("Model:", MODEL);
    console.log("Attachments:", attachments.length);

    // Ask Gemini
    const response = await ai.models.generateContent({
      model: MODEL,
      contents,
      config: {
        systemInstruction:
          "You are Zeno, a friendly, intelligent and helpful AI assistant. " +
          "Give accurate answers in clear, simple language. " +
          "Explain technical topics step by step. " +
          "Provide complete, working code when asked. " +
          "When users attach images or documents, carefully examine " +
          "their contents and answer questions about them. " +
          "Never claim to have examined a file if you cannot access it."
      }
    });

    const reply = response.text;

    if (!reply || !reply.trim()) {
      return res.status(502).json({
        error: "Gemini returned an empty response. Please try again."
      });
    }

    console.log("Zeno successfully generated a response.");

    return res.json({
      reply
    });

  } catch (error) {
    // Keep detailed errors in the server terminal.
    console.error("ZENO API ERROR:", error);

    return res.status(502).json({
      error: "Zeno couldn't respond. Check the server terminal and try again."
    });
  }
});

// Handle oversized or invalid JSON requests
app.use((error, req, res, next) => {
  if (res.headersSent) {
    return next(error);
  }

  if (error.type === "entity.too.large") {
    return res.status(413).json({
      error: "Request is too large. Reduce the attachment size."
    });
  }

  if (error instanceof SyntaxError && error.status === 400) {
    return res.status(400).json({
      error: "Invalid JSON request."
    });
  }

  console.error("SERVER ERROR:", error);

  return res.status(500).json({
    error: "An internal server error occurred."
  });
});

// Start server
const server = app.listen(PORT, () => {
  console.log("----------------------------------");
  console.log("          ZENO AI");
  console.log("----------------------------------");
  console.log(`Server: http://localhost:${PORT}`);
  console.log(`Model: ${MODEL}`);
  console.log("Status: Running");
  console.log("----------------------------------");
});

server.on("error", (error) => {
  if (error.code === "EADDRINUSE") {
    console.error(`Port ${PORT} is already in use.`);
    console.error("Stop the other server or use another port.");
  } else {
    console.error("Server startup error:", error);
  }
});
