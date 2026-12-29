import { useState, type ReactNode, type SyntheticEvent } from 'react';
import { ChevronDown } from 'lucide-react';

export interface DisclosureSectionProps {
  /** Clear section title shown in the summary bar. */
  title: string;
  /** Optional muted one-line subtitle rendered beneath the title when collapsed or expanded. */
  description?: string;
  /** Concise live status summary shown on the header bar (e.g. "已配 3 位角色音色"). */
  summary?: ReactNode;
  /** Optional compact status badge displayed next to the title. */
  badge?: ReactNode;
  /** Optional leading icon rendered beside the title. */
  icon?: ReactNode;
  /** Initial expanded state for uncontrolled usage (defaults to false). */
  defaultOpen?: boolean;
  /** Controlled expanded state (pair with onOpenChange when programmatic expand is needed). */
  open?: boolean;
  /** Callback fired when the disclosure opens or closes. */
  onOpenChange?: (open: boolean) => void;
  /** Stable test identifier applied to `<details>` (and `${testId}-summary` on `<summary>`). */
  testId?: string;
  /** Visual weight: "default" for top-level section groups, "subtle" for nested channel sub-groups. */
  variant?: 'default' | 'subtle';
  /** Optional className appended to the outer `<details>` element. */
  className?: string;
  /** Optional className appended to the expanded content container. */
  contentClassName?: string;
  children: ReactNode;
}

const SUMMARY_FOCUS_RING =
  'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#B35B3D]';

/**
 * Lightweight, single-layer native `<details>` / `<summary>` progressive disclosure primitive.
 *
 * Keeps children mounted in the DOM when collapsed so form inputs, refs, and validation state
 * remain 100% intact during submission without double-nested borders.
 */
export function DisclosureSection({
  title,
  description,
  summary,
  badge,
  icon,
  defaultOpen = false,
  open,
  onOpenChange,
  testId,
  variant = 'default',
  className = '',
  contentClassName = '',
  children,
}: DisclosureSectionProps) {
  const isControlled = open !== undefined;
  const [uncontrolledOpen, setUncontrolledOpen] = useState(defaultOpen);
  const isOpen = isControlled ? open : uncontrolledOpen;

  const handleToggle = (event: SyntheticEvent<HTMLDetailsElement>) => {
    if (event.target !== event.currentTarget) return;
    const nextOpen = event.currentTarget.open;
    if (!isControlled) {
      setUncontrolledOpen(nextOpen);
    }
    if (nextOpen !== isOpen) {
      onOpenChange?.(nextOpen);
    }
  };

  const containerCls =
    variant === 'subtle'
      ? 'rounded-xl border border-[#EAE2D7]/90 bg-[#FFFDFA]/70 open:bg-[#FFFDFA] motion-safe:transition-colors'
      : 'rounded-2xl border border-[#EAE2D7] bg-[#FAF7F2]/65 open:bg-[#FAF7F2]/90 motion-safe:transition-colors';

  const summaryRadiusCls =
    variant === 'subtle'
      ? isOpen
        ? 'rounded-t-xl'
        : 'rounded-xl'
      : isOpen
        ? 'rounded-t-2xl'
        : 'rounded-2xl';

  const summaryPadCls = variant === 'subtle' ? 'px-3.5 py-2.5' : 'px-4 py-3';
  const contentPadCls = variant === 'subtle' ? 'px-3.5 pb-3.5 pt-3' : 'px-4 pb-4 pt-3.5';

  return (
    <details
      open={isOpen}
      onToggle={handleToggle}
      data-testid={testId}
      className={`${containerCls} min-w-0 ${className}`}
    >
      <summary
        data-testid={testId ? `${testId}-summary` : undefined}
        className={`flex items-center justify-between gap-3 ${summaryPadCls} ${summaryRadiusCls} cursor-pointer select-none list-none [&::-webkit-details-marker]:hidden [&::marker]:hidden hover:bg-[#F4EDE3]/70 motion-safe:transition-colors ${SUMMARY_FOCUS_RING}`}
      >
        <div className="flex items-start sm:items-center gap-2.5 min-w-0 flex-1">
          {icon && (
            <span className="shrink-0 mt-0.5 sm:mt-0 text-[#C86D4E]" aria-hidden="true">
              {icon}
            </span>
          )}
          <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-1 sm:gap-3 min-w-0 flex-1">
            <div className="min-w-0">
              <div className="flex flex-wrap items-center gap-x-2 gap-y-1 min-w-0 break-words">
                <span className="text-xs sm:text-[13px] font-semibold text-[#2C2520] leading-snug min-w-0 max-w-full break-words">
                  {title}
                </span>
                {badge && (
                  <span className="inline-flex items-center max-w-full min-w-0 [&>*]:max-w-full [&>*]:whitespace-normal [&>*]:break-words">
                    {badge}
                  </span>
                )}
              </div>
              {description && (
                <p className="text-[11px] text-[#7C7066] leading-relaxed mt-0.5 break-words">
                  {description}
                </p>
              )}
            </div>
            {summary && (
              <span className="inline-flex items-center self-start sm:self-center max-w-full sm:max-w-[320px] sm:rounded-full sm:bg-[#FFFDFA]/90 sm:border sm:border-[#E8E0D5] sm:px-2.5 sm:py-0.5 text-[11px] font-medium text-[#7C7066] sm:text-[#6E6259] shrink-0 min-w-0">
                <span className="truncate">{summary}</span>
              </span>
            )}
          </div>
        </div>

        <span
          aria-hidden="true"
          className="w-6 h-6 rounded-full bg-[#FFFDFA]/85 border border-[#E8E0D5] flex items-center justify-center text-[#7C7066] shrink-0"
        >
          <ChevronDown
            className={`w-3.5 h-3.5 motion-safe:transition-transform motion-safe:duration-200 ${
              isOpen ? 'rotate-180 text-[#B35B3D]' : ''
            }`}
          />
        </span>
      </summary>

      <div
        className={`${contentPadCls} border-t border-[#EAE2D7]/80 space-y-3.5 min-w-0 ${contentClassName}`}
      >
        {children}
      </div>
    </details>
  );
}

export default DisclosureSection;
