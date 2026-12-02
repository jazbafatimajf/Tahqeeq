import React from "react";

export const Header: React.FC = () => {
  return (
    <header className="editorial-header">
      <div>
        <p className="editorial-kicker">Tahqeeq · Bilingual Evidence Review</p>
        <h1 className="editorial-title">Research &amp; Claim Verifier</h1>
        <p className="editorial-subtitle">
          Ask a question or test an empirical claim in Urdu or English against peer-reviewed and
          open-access literature, with verbatim quote verification.
        </p>
      </div>
      <div className="source-pill-row" aria-label="Literature sources">
        <span className="source-pill">OpenAlex</span>
        <span className="source-pill">arXiv</span>
        <span className="source-pill">Europe PMC</span>
      </div>
    </header>
  );
};
