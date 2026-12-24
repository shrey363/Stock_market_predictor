"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { CandlestickChart } from "lucide-react";

const LINKS = [
  { href: "/", label: "Replay" },
  { href: "/market", label: "Market" },
  { href: "/news", label: "News" },
  { href: "/predictions", label: "Predictions" },
  { href: "/models", label: "Models" },
  { href: "/simulation", label: "Simulation" },
  { href: "/methodology", label: "Methodology" },
];

export function Navbar() {
  const pathname = usePathname();
  return (
    <div className="navbar-wrap">
      <nav className="navbar" aria-label="Dashboard pages">
        <span className="brand">
          <CandlestickChart size={18} strokeWidth={1.75} aria-hidden="true" />
          Stock Market Predictor
        </span>
        <div className="nav-links">
          {LINKS.map(({ href, label }) => (
            <Link
              key={href}
              href={href}
              className={pathname === href ? "active" : ""}
            >
              {label}
            </Link>
          ))}
        </div>
        <span className="sim-tag">Simulated</span>
      </nav>
    </div>
  );
}
