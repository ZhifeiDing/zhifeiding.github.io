document.addEventListener('DOMContentLoaded', function() {
  const tocList = document.getElementById('toc-list');
  const postContent = document.querySelector('.post-content');
  if (!tocList || !postContent) return;

  // 提取文章中的h2-h4标题
  const headings = postContent.querySelectorAll('h2, h3, h4');
  if (headings.length === 0) {
    tocList.parentElement.parentElement.style.display = 'none';
    return;
  }

  // 生成ToC列表项
  headings.forEach(heading => {
    // 自动为无ID的标题生成ID
    if (!heading.id) {
      heading.id = heading.textContent.trim().toLowerCase().replace(/\s+/g, '-');
    }

    const li = document.createElement('li');
    const a = document.createElement('a');
    a.href = `#${heading.id}`;
    a.textContent = heading.textContent;
    li.classList.add(`toc-level-${heading.tagName.toLowerCase()}`);
    li.appendChild(a);
    tocList.appendChild(li);
  });

  // 用IntersectionObserver实现滚动时的当前标题高亮
  const observerOptions = {
    root: null,
    rootMargin: '0px',
    threshold: 0.1
  };

  const observer = new IntersectionObserver(function(entries) {
    entries.forEach(entry => {
      const tocLink = document.querySelector(`.toc a[href="#${entry.target.id}"]`);
      if (!tocLink) return;

      if (entry.isIntersecting) {
        document.querySelectorAll('.toc a.active').forEach(link => link.classList.remove('active'));
        tocLink.classList.add('active');
        tocLink.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
      }
    });
  }, observerOptions);

  headings.forEach(heading => observer.observe(heading));

  // 点击ToC项平滑滚动到对应标题
  document.querySelectorAll('.toc a').forEach(link => {
    link.addEventListener('click', function(e) {
      e.preventDefault();
      const targetElement = document.querySelector(this.getAttribute('href'));
      if (targetElement) {
        targetElement.scrollIntoView({ behavior: 'smooth' });
      }
    });
  });
});
