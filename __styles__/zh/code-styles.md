# 代码风格

可读性第一。

## 通用规则

- 使用 ASD-STE100 非严格模式，以学术美式英语为后备。
- 每个名称使用有意义的完整单词。
  无例外。
- 不使用缩写。
- 为每个函数、类型、模块和常量写文档字符串。
  无例外。
- 在文档中，每个完整句子占一行或多行完整行。
  此规则适用于 `README.md` 和所有其他文档。
- 每段自然语言文本遵循 `natural-language-styles.md`。
- 对 LaTeX、Typst、Markdown 等标记语言，在源文件中，每个完整自然语言句子以一次换行结束。
  长句内部可用换行改善可读性。
  每个完整自然语言段落以两次换行结束。
- 对编程语言中的文档字符串，每个完整自然语言句子以一次换行结束。
  长句内部可用换行改善可读性。
  每个完整自然语言段落以两次换行结束。
- 行长上限为 119 个字符。
- 用换行改善可读性并满足行长限制。
- 写人类可理解、最小、必要的测试。
- 复现基线：
  - 把所有输入数据放入只读的 `inputs/` 目录。
  - 把所有输出数据放入可读写且临时的 `.outputs/` 目录。
  - 记录所报告结果的工具版本和随机种子。
- 使用 UTF-8 和 LF。
- 每个文件以换行结束。

## 排版

- 所有编程语言优先使用开源且免费的等宽字体。
- 渲染代码时不要连字。

## Python

- 使用 Google Python 风格指南。
- 使用 4 空格缩进。
- 函数和变量使用 `snake_case`。
- 公开函数使用类型标注。
- 使用 Google 风格文档字符串。
- 使用 `ruff` 格式化并整理导入。
- 数值测试使用 `pytest` 和 `pytest.approx`。

## C 与 C++

- C++ 使用 Google C++ 风格指南。
- C 使用 SEI CERT C 编码标准。
- 使用 2 空格缩进。
- C 使用 C17，C++ 使用 C++20。
- 函数和变量使用 `snake_case`。
- 类型使用 `CamelCase`。
- 以警告为错误进行编译。
- 不触发未定义行为。
- 使用定宽整数类型。
- 为每个函数、类型和常量写 Doxygen 注释。

### C

- 公开结构体类型使用 `typedef struct`。
- 让 `malloc()` 与 `free()` 配对。
- 使用 `snprintf()` 而不使用 `sprintf()`。
- 大小使用 `size_t`。
- 测试使用 Unity 或 CMocka。

### C++

- 使用 RAII。
- 使用 `std::unique_ptr`、`std::vector` 和 `std::string`。
- 不使用裸 `new` 或 `delete`。
- 使用 `enum class`。
- 测试使用 GoogleTest、Catch2 或 doctest。

## R

- 使用 tidyverse 风格指南。
- 使用 2 空格缩进。
- 函数和变量使用 `snake_case`。
- 使用 `<-` 赋值。
- 使用 `TRUE` 和 `FALSE`。
- 存在清晰的向量形式时使用向量化。
- 使用 roxygen2 注释。
- 使用 `testthat`。
- 生成随机数前调用 `set.seed()`。

## MATLAB

- 使用 MATLAB Style Guidelines 2.0。
- 使用 4 空格缩进。
- 函数和变量使用 `lowerCamelCase`。
- 类使用 `UpperCamelCase`。
- 每个公开函数使用 `arguments` 块。
- 循环前预分配数组。
- 使用帮助头。
- 使用 `matlab.unittest`。
- 生成随机数前调用 `rng(seed, "twister")`。

## Fortran

- 使用 Fortran-lang 最佳实践。
- 使用 2 空格缩进。
- 名称使用 `snake_case`。
- 每个程序单元使用 `implicit none`。
- 每个哑元参数使用 `intent`。
- 使用 `allocatable` 而不使用 `pointer`。
- 致命错误使用 `error stop`。
- 使用 Doxygen 或 FORD 注释。
- 使用 `test-drive` 与 `fpm`。

## TypeScript

- 使用 Google TypeScript 风格指南。
- 使用 2 空格缩进。
- 函数和变量使用 `camelCase`。
- 类型使用 `PascalCase`。
- 默认使用 `const`。
- 不使用 `any`。
- 导出函数使用显式返回类型。
- 使用 JSDoc 注释。
- 使用 `node:test`。

## JavaScript

- 使用 Google JavaScript 风格指南。
- 使用 2 空格缩进。
- 函数和变量使用 `camelCase`。
- 类使用 `PascalCase`。
- 默认使用 `const`。
- 使用 `===` 和 `!==`。
- 使用 ECMAScript 模块。
- 使用 JSDoc 注释。
- 使用 `node:test`。

## SQL

- 项目内使用同一种 SQL 风格。
- 关键字大写。
- 表和列使用 `snake_case`。
- 使用显式 `JOIN` 子句。
- 生产查询不使用 `SELECT *`。
- 使用参数化查询。
- 为每个表、视图和函数写注释。
- 在临时数据库上测试查询。

## 后备规则

- 使用通用规则。
- 相关语言使用最接近的语言章节。
- 伪代码使用 CLRS 伪代码约定。
- 说明输入、输出、下标基和复杂度。
- 使用 `<-` 赋值，使用 `=` 表示相等。
- 契约使用 `require` 和 `ensure`。
