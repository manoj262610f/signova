import type { SignSvgPose } from '../types/signova';

interface HandDiagramSvgProps {
  pose: SignSvgPose;
  size?: number;
  className?: string;
}

/**
 * Clean, bespoke anatomical SVG hand posture diagram for ISL sign cards.
 * Shows extended vs curled fingers, pinch contact, two-hand indicator, and directional motion cue.
 */
export function HandDiagramSvg({ pose, size = 84, className = '' }: HandDiagramSvgProps) {
  const activeStroke = '#4F46E5';
  const activeFill = 'rgba(79, 70, 229, 0.14)';
  const curledStroke = '#94A3B8';
  const curledFill = 'rgba(148, 163, 184, 0.14)';

  const renderFinger = (
    x: number,
    baseY: number,
    tipY: number,
    extended: boolean,
    pinched?: boolean
  ) => {
    if (pinched) {
      return (
        <path
          d={`M ${x} ${baseY} Q ${x - 10} ${baseY - 12} ${x - 14} ${baseY - 4}`}
          fill="none"
          stroke={activeStroke}
          strokeWidth={4.5}
          strokeLinecap="round"
        />
      );
    }
    if (extended) {
      return (
        <line
          x1={x}
          y1={baseY}
          x2={x}
          y2={tipY}
          stroke={activeStroke}
          strokeWidth={5.2}
          strokeLinecap="round"
        />
      );
    }
    return (
      <path
        d={`M ${x} ${baseY} C ${x} ${baseY - 8}, ${x + 1} ${baseY - 10}, ${x} ${baseY + 2}`}
        fill="none"
        stroke={curledStroke}
        strokeWidth={4.5}
        strokeLinecap="round"
      />
    );
  };

  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 96 96"
      fill="none"
      aria-hidden="true"
      className={className}
    >
      {/* Subtle two-hand shadow silhouette if 2 hands required */}
      {pose.twoHands && (
        <g opacity="0.38" transform="translate(10, -4)">
          <rect
            x="30"
            y="46"
            width="28"
            height="30"
            rx="10"
            fill={curledFill}
            stroke={curledStroke}
            strokeWidth="1.5"
            strokeDasharray="3 2"
          />
          <line x1="35" y1="46" x2="35" y2="24" stroke={curledStroke} strokeWidth="4" strokeLinecap="round" />
          <line x1="43" y1="44" x2="43" y2="20" stroke={curledStroke} strokeWidth="4" strokeLinecap="round" />
          <line x1="51" y1="46" x2="51" y2="23" stroke={curledStroke} strokeWidth="4" strokeLinecap="round" />
        </g>
      )}

      {/* Main Palm */}
      <path
        d="M 28 50 C 28 45, 32 42, 37 42 L 57 42 C 62 42, 65 46, 65 51 L 63 72 C 62 79, 55 83, 47 83 C 38 83, 30 78, 28 70 Z"
        fill={activeFill}
        stroke={activeStroke}
        strokeWidth="2"
        strokeLinejoin="round"
      />

      {/* Thumb */}
      {pose.pinch ? (
        <path
          d="M 29 63 Q 22 50 26 42"
          stroke={activeStroke}
          strokeWidth="5"
          strokeLinecap="round"
        />
      ) : pose.thumbUp ? (
        <line
          x1="29"
          y1="56"
          x2="24"
          y2="24"
          stroke={activeStroke}
          strokeWidth="5.4"
          strokeLinecap="round"
        />
      ) : pose.thumb ? (
        <line
          x1="29"
          y1="61"
          x2="13"
          y2="46"
          stroke={activeStroke}
          strokeWidth="5.2"
          strokeLinecap="round"
        />
      ) : (
        <path
          d="M 29 61 Q 36 56 44 58"
          stroke={curledStroke}
          strokeWidth="4.5"
          strokeLinecap="round"
        />
      )}

      {/* Pinch contact ring highlight */}
      {pose.pinch && (
        <circle cx="25" cy="41" r="4" fill="#10B981" fillOpacity="0.25" stroke="#10B981" strokeWidth="1.5" />
      )}

      {/* Index, Middle, Ring, Pinky */}
      {renderFinger(35, 43, 17, pose.index, pose.pinch)}
      {renderFinger(44, 42, 13, pose.middle)}
      {renderFinger(53, 43, 16, pose.ring)}
      {renderFinger(61, 46, 24, pose.pinky)}

      {/* Motion cue arrows */}
      {pose.motionArrow === 'forward' && (
        <path d="M 74 34 L 84 26 M 84 26 L 77 25 M 84 26 L 83 33" stroke="#059669" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
      )}
      {pose.motionArrow === 'upward' && (
        <path d="M 78 52 L 78 32 M 78 32 L 73 37 M 78 32 L 83 37" stroke="#059669" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
      )}
      {pose.motionArrow === 'together' && (
        <path d="M 14 26 L 24 26 M 24 26 L 20 22 M 24 26 L 20 30 M 82 26 L 72 26 M 72 26 L 76 22 M 72 26 L 76 30" stroke="#059669" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
      )}
      {pose.motionArrow === 'inward' && (
        <path d="M 78 24 Q 84 34 74 42 M 74 42 L 75 36 M 74 42 L 80 41" stroke="#059669" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
      )}
      {pose.motionArrow === 'wave' && (
        <path d="M 72 20 Q 77 15 82 20 Q 87 25 82 30" stroke="#059669" strokeWidth="1.8" strokeLinecap="round" />
      )}
    </svg>
  );
}
