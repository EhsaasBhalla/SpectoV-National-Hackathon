import { Check, Trophy } from "lucide-react";

import styles from "./MissionTracker.module.css";

export function MissionTracker({ missions = [] }) {
  const totalXp = missions.reduce((sum, m) => sum + m.xp, 0);
  const earnedXp = missions.filter((m) => m.done).reduce((sum, m) => sum + m.xp, 0);
  const doneCount = missions.filter((m) => m.done).length;
  const level = doneCount + 1;
  const pct = totalXp ? Math.round((earnedXp / totalXp) * 100) : 0;

  return (
    <section className={styles.box} aria-label="Operator exploration checklist">
      <div className={styles.head}>
        <span className={styles.level}>
          <Trophy size={13} aria-hidden="true" />
          <span>LVL {level}</span>
        </span>
        <span className={styles.xp}>
          {earnedXp} / {totalXp} XP
        </span>
      </div>

      <div
        className={styles.bar}
        role="progressbar"
        aria-valuenow={pct}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-label="Console exploration progress"
      >
        <span className={styles.barFill} style={{ width: `${pct}%` }} />
      </div>

      <ul className={styles.list}>
        {missions.map((m) => (
          <li key={m.id} className={styles.item} data-done={m.done ? "true" : "false"}>
            <span className={styles.check} aria-hidden="true">
              {m.done ? <Check size={10} /> : null}
            </span>
            <span className={styles.label}>{m.label}</span>
            <span className={styles.itemXp}>+{m.xp}</span>
          </li>
        ))}
      </ul>
    </section>
  );
}
