"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

const LINKS = [
  { href: "/", label: "Live replay" },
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
    <nav className="navbar" aria-label="Dashboard pages">
      <span className="brand">Stock Market Predictor</span>
      <div className="nav-links">
        {LINKS.map(({ href, label }) => {
          const active = pathname === href;
          return (
            <Link key={href} href={href} className={active ? "active" : ""}>
              {label}
            </Link>
          );
        })}
      </div>
    </nav>
  );
}
