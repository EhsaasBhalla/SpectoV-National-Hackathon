import { useRef } from "react";
import { Moon, Sun } from "lucide-react";

import { useInfera } from "../../state/InferaContext.jsx";
import styles from "./ThemeToggle.module.css";

export function ThemeToggle({ className = "" }) {
  const { theme, toggleTheme } = useInfera();
  const btnRef = useRef(null);
  const isLight = theme === "light";

  return (
    <button
      ref={btnRef}
      type="button"
      className={`${styles.toggleBtn} ${className}`.trim()}
      onClick={(e) => toggleTheme(e.currentTarget || btnRef.current)}
      aria-label={isLight ? "Switch to dark theme" : "Switch to light theme"}
      aria-pressed={isLight}
      title={isLight ? "Switch to dark mode" : "Switch to light mode"}
      data-testid="theme-toggle-btn"
    >
      <span className={styles.iconWrap} aria-hidden="true">
        {isLight ? <Moon size={16} strokeWidth={2} /> : <Sun size={16} strokeWidth={2} />}
      </span>
    </button>
  );
}
