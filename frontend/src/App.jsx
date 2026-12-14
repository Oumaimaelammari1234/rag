import { useState } from "react";
import "./App.css";

const API_URL = import.meta.env.VITE_API_URL || "/api";

const suggestions = [
  "Quelle est la durée normale du travail hebdomadaire ?",
  "Quels sont les droits liés à la formation continue ?",
  "Quelles règles concernent le travail de nuit ?",
];

function App() {
  const [question, setQuestion] = useState("");
  const [messages, setMessages] = useState([]);
  const [loading, setLoading] = useState(false);
  const [sourceOuverte, setSourceOuverte] = useState(null);

  async function envoyerQuestion(texte = question) {
    const questionEnvoyee = texte.trim();
    if (!questionEnvoyee || loading) return;

    setQuestion("");
    setMessages((precedents) => [
      ...precedents,
      { role: "user", content: questionEnvoyee },
    ]);
    setLoading(true);

    try {
      const response = await fetch(`${API_URL}/ask`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: questionEnvoyee }),
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "La requête a échoué.");
      }

      setMessages((precedents) => [
        ...precedents,
        {
          role: "assistant",
          content: data.answer,
          sources: Array.isArray(data.sources) ? data.sources : [],
          refused: data.refused === true,
        },
      ]);
    } catch (error) {
      setMessages((precedents) => [
        ...precedents,
        {
          role: "error",
          content:
            error.message ||
            "Impossible de joindre l’API. Vérifie que FastAPI fonctionne sur le port 8001.",
        },
      ]);
    } finally {
      setLoading(false);
    }
  }

  function gererEnvoi(event) {
    event.preventDefault();
    envoyerQuestion();
  }

  function nouvelleConversation() {
    setMessages([]);
    setSourceOuverte(null);
    setQuestion("");
  }

  return (
    <main className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <img
            className="brand-logo"
            src="/assistant-juridique.png"
            alt="Assistant juridique pour loi du travail marocaine"
          />
        </div>

        <button className="new-chat" onClick={nouvelleConversation}>
          <span>＋</span> Nouvelle conversation
        </button>

        <div className="sidebar-section">
          <p className="section-label">ESPACE DE TRAVAIL</p>
          <div className="nav-item active">
            <span>◈</span> Assistant juridique
          </div>
        </div>

        <div className="sidebar-bottom">
          <div className="status-row">
            <i /> API locale
          </div>
          <div className="status-row">
            <i /> Qdrant · lois marocaines
          </div>

          <div className="model-card">
            <span className="model-icon">✳</span>
            <div>
              <small>MODÈLE LOCAL</small>
              <strong>Qwen 3 · 0.6B</strong>
            </div>
          </div>

          <div className="profile">
            <div className="avatar">DS</div>
            <div>
              <strong>Projet RAG</strong>
              <small>Recherche juridique</small>
            </div>
            <span className="profile-menu">•••</span>
          </div>
        </div>
      </aside>

      <section className="workspace">
        <header className="topbar">
          <div className="breadcrumb">
            Espace de travail <span>/</span> <b>Assistant</b>
          </div>

          <div className="topbar-right">
            <span className="privacy">
              <i /> Traitement local
            </span>
            <button className="icon-button" title="Paramètres">
              ⚙
            </button>
          </div>
        </header>

        <section className="chat-area">
          {messages.length === 0 ? (
            <div className="welcome">
              <div className="eyebrow">
                <span /> ASSISTANT RAG · DROIT MAROCAIN
              </div>

              <h1>
                Bonjour, que souhaitez-vous
                <br />
                comprendre aujourd’hui ?
              </h1>

              <p className="welcome-copy">
                Posez une question sur les textes juridiques du corpus. Les
                réponses s’appuient sur des passages retrouvés et leurs
                références.
              </p>

              <div className="suggestions">
                {suggestions.map((item) => (
                  <button key={item} onClick={() => envoyerQuestion(item)}>
                    <span>↗</span>
                    {item}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className="conversation">
              <div className="conversation-title">
                <div>
                  <span className="live-dot" /> Conversation en cours
                </div>
                <span>Sources vérifiables</span>
              </div>

              {messages.map((message, index) => (
                <article className={`message ${message.role}`} key={index}>
                  <div className="message-avatar">
                    {message.role === "user" ? (
                      "VO"
                    ) : message.role === "error" ? (
                      "!"
                    ) : (
                      <img
                        className="assistant-avatar-icon"
                        src="/icone.png"
                        alt=""
                      />
                    )}
                  </div>

                  <div className="message-body">
                    <div className="message-label">
                      {message.role === "user"
                        ? "Vous"
                        : message.role === "error"
                          ? "Erreur"
                          : "Assistant juridique"}
                    </div>

                    <p>{message.content}</p>

                    {!message.refused && message.sources?.length > 0 && (
                      <div className="sources">
                        <div className="sources-heading">
                          <span>▤</span> Sources consultées
                          <b>{message.sources.length}</b>
                        </div>

                        {message.sources.map((source) => {
                          const cle = `${index}-${source.id}`;
                          const estOuverte = sourceOuverte === cle;

                          return (
                            <button
                              type="button"
                              className={`source-card ${
                                estOuverte ? "expanded" : ""
                              }`}
                              key={cle}
                              onClick={() =>
                                setSourceOuverte(estOuverte ? null : cle)
                              }
                              aria-expanded={estOuverte}
                            >
                              <span className="source-file">PDF</span>

                              <span className="source-info">
                                <strong>{source.document}</strong>
                                <span>
                                  {source.article || "Référence non précisée"}
                                  {source.pages
                                    ? ` · page(s) ${source.pages}`
                                    : ""}
                                </span>
                              </span>

                              <span className="source-score">
                                {typeof source.score === "number"
                                  ? `RRF ${source.score.toFixed(4)}`
                                  : ""}
                              </span>

                              {estOuverte && (
                                <span className="source-excerpt">
                                  <strong>Extrait du segment</strong>
                                  <span>
                                    {source.extrait ||
                                      "Aucun extrait disponible. Vérifie que le backend renvoie le champ « extrait »."}
                                  </span>
                                </span>
                              )}
                            </button>
                          );
                        })}
                      </div>
                    )}
                  </div>
                </article>
              ))}

              {loading && (
                <div className="loading-row">
                  <div className="message-avatar">
                    <img
                      className="assistant-avatar-icon"
                      src="/icone.png"
                      alt=""
                    />
                  </div>
                  <div>
                    <span className="typing-dots">•••</span>
                    <small>
                      Recherche dans le corpus et génération de la réponse…
                    </small>
                  </div>
                </div>
              )}
            </div>
          )}
        </section>

        <footer className="composer-wrap">
          <form className="composer" onSubmit={gererEnvoi}>
            <textarea
              value={question}
              onChange={(event) => setQuestion(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === "Enter" && !event.shiftKey) {
                  event.preventDefault();
                  envoyerQuestion();
                }
              }}
              placeholder="Posez votre question juridique…"
              rows="1"
            />

            <button
              type="submit"
              disabled={!question.trim() || loading}
              aria-label="Envoyer"
            >
              {loading ? "…" : "↑"}
            </button>
          </form>

          <div className="composer-note">
            <span>◈</span>
            Les réponses générées par IA doivent être vérifiées dans les textes
            sources.
            <span className="keyboard-hint">
              Entrée pour envoyer · Maj + Entrée pour une nouvelle ligne
            </span>
          </div>
        </footer>
      </section>
    </main>
  );
}

export default App;