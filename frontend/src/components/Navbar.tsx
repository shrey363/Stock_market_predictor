"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import {
  BarChart3,
  BookOpen,
  CandlestickChart,
  GitCompare,
  Newspaper,
  PlayCircle,
  Target,
  Wallet,
} from "lucide-react";

const LINKS = [
  { href: "/", label: "Replay", Icon: PlayCircle },
  { href: "/market", label: "Market", Icon: BarChart3 },
  { href: "/news", label: "News", Icon: Newspaper },
  { href: "/predictions", label: "Predictions", Icon: Target },
  { href: "/models", label: "Models", Icon: GitCompare },
  { href: "/simulation", label: "Simulation", Icon: Wallet },
  { href: "/methodology", label: "Methodology", Icon: BookOpen },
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
          {LINKS.map(({ href, label, Icon }) => (
            <Link
              key={href}
              href={href}
              className={`icon-inline ${pathname === href ? "active" : ""}`}
            >
              <Icon size={15} strokeWidth={1.75} aria-hidden="true" />
              {label}
            </Link>
          ))}
        </div>
        <span className="sim-tag">Simulated</span>
      </nav>
    </div>
  );
}
