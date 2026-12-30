import express from "express";
import dotenv from "dotenv";
import { ChatGroq } from "@langchain/groq";
import { z } from "zod";
import { GoogleGenerativeAIEmbeddings } from "@langchain/google-genai";
import { TaskType } from "@google/generative-ai";
import { QdrantVectorStore } from "@langchain/qdrant";
import fs from "fs"
import { PDFParse } from "pdf-parse";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";

dotenv.config();

const app = express();
const port = process.env.PORT || 8000;

app.use(express.json());


app.get("/", (req, res) => {
  res.send("Express server is running!");
});
const model=new ChatGroq({
     model: "openai/gpt-oss-120b"
})

const embeddings = new GoogleGenerativeAIEmbeddings({
  model: "gemini-embedding-001", // 3072 dimensions by default
  apiKey: process.env.GOOGLE_API_KEY,
    taskType: TaskType.RETRIEVAL_DOCUMENT,
    title: "Document title",// 768 dimensions
});

const vectorStore = await QdrantVectorStore.fromExistingCollection(embeddings, {
  url: process.env.QDRANT_URL,
  collectionName: "nodejsDocumentation",
  apiKey: process.env.QDRANT_API_KEY
});

const upload = async () => {
  const path = "./knowledge.pdf"
  const buffer = fs.readFileSync(path);
  const pdfResult = new PDFParse({ data: buffer })
  const result = await pdfResult.getText();
  const text = result.text
  const splitter = new RecursiveCharacterTextSplitter({ chunkSize: 100, chunkOverlap: 0 })
  const docs = await splitter.createDocuments([text])
  await vectorStore.addDocuments(docs)
}
upload();

app.listen(port, () => {
  console.log(`Server running on port ${port}`);
});