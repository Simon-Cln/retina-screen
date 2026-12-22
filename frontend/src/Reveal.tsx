import { useEffect, useRef, useState, type ReactNode } from "react";

/** Fades its content in, with a slight rise, the first time it scrolls into view. */
export default function Reveal({ children, className = "" }: { children: ReactNode; className?: string }) {
  const element = useRef<HTMLDivElement>(null);
  const [shown, setShown] = useState(false);

  useEffect(() => {
    const observer = new IntersectionObserver(
      ([entry]) => {
        if (entry.isIntersecting) {
          setShown(true);
          observer.disconnect();
        }
      },
      { rootMargin: "0px 0px -8% 0px" },
    );
    observer.observe(element.current!);
    return () => observer.disconnect();
  }, []);

  return (
    <div
      ref={element}
      className={`transition duration-700 ease-out ${shown ? "" : "translate-y-3 opacity-0"} ${className}`}
    >
      {children}
    </div>
  );
}
