/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      colors: {
        surface: {
          0: '#090b10',
          1: '#0e1118',
          2: '#141925',
          3: '#1b2232',
          4: '#242d42',
        },
        accent: {
          DEFAULT: '#6366f1',
          soft: '#818cf8',
          cyan: '#22d3ee',
          emerald: '#34d399',
          amber: '#fbbf24',
        },
      },
      fontFamily: {
        sans: ['Inter', 'ui-sans-serif', 'system-ui', '-apple-system', 'sans-serif'],
        mono: ['JetBrains Mono', 'ui-monospace', 'SFMono-Regular', 'Menlo', 'monospace'],
      },
      boxShadow: {
        glow: '0 0 40px -12px rgba(99, 102, 241, 0.45)',
      },
    },
  },
  plugins: [],
}
