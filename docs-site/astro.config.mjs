import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';

export default defineConfig({
  site: 'https://stillwater-sc.github.io',
  base: '/mp-dsp-python',
  markdown: {
    remarkPlugins: [remarkMath],
    rehypePlugins: [rehypeKatex],
  },
  integrations: [
    starlight({
      title: 'Mixed-Precision DSP for Python',
      description: 'Python integration layer for the mixed-precision DSP C++ library: nanobind bindings, matplotlib visualizations, and Jupyter notebooks',
      customCss: [
        'katex/dist/katex.min.css',
      ],
      social: [
        { icon: 'github', label: 'GitHub', href: 'https://github.com/stillwater-sc/mp-dsp-python' },
      ],
      editLink: {
        baseUrl: 'https://github.com/stillwater-sc/mp-dsp-python/edit/main/docs-site/',
      },
      sidebar: [
        {
          label: 'Getting Started',
          autogenerate: { directory: 'getting-started' },
        },
        {
          label: 'Guides',
          autogenerate: { directory: 'guides' },
        },
        {
          label: 'API Reference',
          autogenerate: { directory: 'api' },
        },
        {
          label: 'Development',
          autogenerate: { directory: 'development' },
        },
        {
          label: 'Related',
          items: [
            { label: 'mp-dsp (the C++ library)', link: 'https://stillwater-sc.github.io/mp-dsp/' },
            { label: 'Universal', link: 'https://stillwater-sc.github.io/universal/' },
            { label: 'MTL5', link: 'https://stillwater-sc.github.io/mtl5/' },
          ],
        },
      ],
    }),
  ],
});
